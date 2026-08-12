"""
AutoPlanBench "basic" pipeline, endpoint-agnostic.

A faithful two-step reimplementation of APB's ``basic`` approach in this
harness's idiom, over *any* OpenAI-compatible endpoint via the injected
``llm_call`` -- not tied to OpenAI or Ollama. It replaces the earlier
simplification (feed APB's NL encoding as context, ask for PDDL directly),
which both skipped APB's translation step and imported a gpt-4o preprocessing
crutch the lmdl/pddl arms never got.

Two LLM stages, both through ``llm_call``:

  1. NL domain description (``generate_nl_domain``): a NL template per predicate
     and a NL description per action, generated from the *formal signatures*.
     APB authors these with an LLM rather than by hand, so we do too -- the
     baseline represents APB, not LMDL's hand-authored templates. Because it
     runs through ``llm_call``, the same model that plans also writes the NL,
     so there is no cross-model preprocessing advantage.

  2. Plan then translate (``evaluate_apb_basic_plan``): the model first writes
     an NL plan (a sequence of instructions from the NL domain + NL problem),
     then translates that NL plan into a PDDL action sequence. The result is
     validated by forward simulation, on the same validity ladder as the other
     pipelines (structural / type / plan).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from lmdl.schema import DomainSchema, PredicateSpec, ProblemSpec, ActionSpec
from experiments.harness.context import ContextResult, count_tokens
from experiments.harness.evaluate import _parse_pddl_plan, _typecheck_pddl_steps
from experiments.harness.metrics import TrialResult
from experiments.harness.simulate import simulate_plan

LLMCall = Callable[[str], str]


@dataclass
class NLDomain:
    """An APB-style natural-language domain encoding, LLM-generated.

    ``predicate_templates`` map each predicate to a sentence with ``{?arg}``
    placeholders; ``action_descriptions`` map each action to a NL sentence.
    ``text`` is the rendered encoding used as prompt context; ``gen_tokens``
    is the LLM output spent generating it (a preprocessing cost).
    """

    predicate_templates: Dict[str, str]
    action_descriptions: Dict[str, str]
    text: str
    gen_tokens: int


_PRED_INSTRUCTION = """\
Write a one-sentence natural-language template for this PDDL predicate. Include
every argument as {{?name}} (curly braces, question mark, the exact argument
name). Output only the sentence, lowercase, no quotes, no trailing punctuation.

Predicate: {signature}
"""

_ACTION_INSTRUCTION = """\
Write a one-sentence natural-language description of what this action does.
Include every parameter as {{?name}} (curly braces, question mark, the exact
parameter name). Output only the sentence, lowercase, no quotes.

Action: {signature}
  preconditions: {pre}
  effects (add): {add}
  effects (delete): {delete}
"""


def _predicate_signature(name: str, pred: PredicateSpec) -> str:
    """Render a predicate's formal signature ``name(a: t, b: t)``."""
    args = ", ".join(f"{a.name}: {a.type}" for a in pred.args)
    return f"{name}({args})" if args else f"{name}()"


def _action_signature(name: str, action: ActionSpec) -> str:
    """Render an action's formal parameter signature."""
    params = ", ".join(f"{p.name}: {p.type}" for p in action.params)
    return f"{name}({params})"


def _atoms_text(atoms: List[List[str]]) -> str:
    """Compact symbolic rendering of a list of atom templates."""
    parts = [a[0] if len(a) == 1 else f"{a[0]}({', '.join(a[1:])})" for a in atoms]
    return ", ".join(parts) or "—"


def _clean(reply: str) -> str:
    """Strip fences/quotes/whitespace from a one-line LLM reply."""
    text = re.sub(r"```[a-z]*", "", reply).strip().strip('"').strip()
    return text.splitlines()[0].strip() if text else ""


def _has_all_vars(text: str, names: List[str]) -> bool:
    """Whether ``{?name}`` appears for every required name."""
    return all("{?" + n + "}" in text for n in names)


def _fallback_template(pred: PredicateSpec) -> str:
    """A mechanical template used when the LLM output is unusable."""
    if not pred.args:
        return pred.name
    slots = " ".join("{?" + a.name + "}" for a in pred.args)
    return f"{pred.name} {slots}"


def generate_nl_domain(
    schema: DomainSchema, llm_call: LLMCall, max_retries: int = 2
) -> NLDomain:
    """Generate an APB-style NL domain encoding via ``llm_call``.

    Each predicate gets a ``{?arg}`` template and each action a NL description,
    generated from the formal signatures. Invalid replies (missing an argument)
    are retried, then fall back to a mechanical rendering so generation always
    yields a usable, complete encoding.

    :param schema: The domain to describe.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra attempts per predicate/action on invalid output.
    :returns: The generated NL domain encoding.
    """
    gen_tokens = 0
    templates: Dict[str, str] = {}
    for name, pred in schema.predicates.items():
        arg_names = [a.name for a in pred.args]
        template = _fallback_template(pred)
        for _ in range(max_retries + 1):
            reply = llm_call(
                _PRED_INSTRUCTION.format(signature=_predicate_signature(name, pred))
            )
            gen_tokens += count_tokens(reply)
            candidate = _clean(reply)
            if candidate and _has_all_vars(candidate, arg_names):
                template = candidate
                break
        templates[name] = template

    descriptions: Dict[str, str] = {}
    for name, action in schema.actions.items():
        param_names = [p.name for p in action.params]
        description = f"{name} " + " ".join("{?" + n + "}" for n in param_names)
        prompt = _ACTION_INSTRUCTION.format(
            signature=_action_signature(name, action),
            pre=_atoms_text(action.pre),
            add=_atoms_text(action.add),
            delete=_atoms_text(action.delete),
        )
        for _ in range(max_retries + 1):
            reply = llm_call(prompt)
            gen_tokens += count_tokens(reply)
            candidate = _clean(reply)
            if candidate and _has_all_vars(candidate, param_names):
                description = candidate
                break
        descriptions[name] = description

    return NLDomain(
        predicate_templates=templates,
        action_descriptions=descriptions,
        text=_render_encoding(schema, templates, descriptions),
        gen_tokens=gen_tokens,
    )


def _render_encoding(
    schema: DomainSchema,
    templates: Dict[str, str],
    descriptions: Dict[str, str],
    exclude_action: Optional[str] = None,
) -> str:
    """Assemble the NL predicate templates and action descriptions into the
    encoding text used as prompt context.

    :param exclude_action: Optionally omit one action (its whole line), e.g. so
        it can serve as a held-out generation target.
    """
    lines = ["The world is described with these facts:"]
    for name in schema.predicates:
        lines.append(f"  - {templates[name]}")
    lines.append("")
    lines.append("You can take these actions:")
    for name, action in schema.actions.items():
        if name == exclude_action:
            continue
        sig = _action_signature(name, action)
        lines.append(f"  - {sig}: {descriptions[name]}")
    return "\n".join(lines)


def nl_domain_context(
    nl_domain: NLDomain, schema: DomainSchema, exclude_action: Optional[str] = None
) -> ContextResult:
    """Render an :class:`NLDomain` as a prompt context, matching the shape the
    experiment harness expects.

    :param nl_domain: The generated NL domain encoding.
    :param schema: The domain schema (for action signatures / ordering).
    :param exclude_action: Optionally hold out one action (generation target).
    :returns: The context text and its token count, tagged ``"apb_nl"``.
    """
    text = _render_encoding(
        schema,
        nl_domain.predicate_templates,
        nl_domain.action_descriptions,
        exclude_action=exclude_action,
    )
    return ContextResult(text=text, token_count=count_tokens(text), source="apb_nl")


def _render_atom_nl(
    atom: List[str], schema: DomainSchema, templates: Dict[str, str]
) -> str:
    """Render a ground atom via its generated ``{?arg}`` template."""
    name, objs = atom[0], atom[1:]
    pred = schema.predicates.get(name)
    template = templates.get(name)
    if pred is None or not template or len(pred.args) != len(objs):
        return atom[0] if len(atom) == 1 else f"{atom[0]}({', '.join(objs)})"
    text = template
    for arg, obj in zip(pred.args, objs):
        text = text.replace("{?" + arg.name + "}", obj)
    return text


def _render_problem_nl(
    problem: ProblemSpec, schema: DomainSchema, templates: Dict[str, str]
) -> str:
    """Render a problem as NL using the generated predicate templates."""
    by_sort: Dict[str, List[str]] = defaultdict(list)
    for obj, sort in problem.objects.items():
        by_sort[sort].append(obj)
    obj_lines = [
        f"  {sort}: {', '.join(sorted(objs))}" for sort, objs in sorted(by_sort.items())
    ]
    init_lines = [
        f"  - {_render_atom_nl(a, schema, templates)}" for a in sorted(problem.init)
    ]
    goal_lines = [f"  - {_render_atom_nl(a, schema, templates)}" for a in problem.goal]
    return (
        "Objects:\n"
        + "\n".join(obj_lines)
        + "\n\nInitial state:\n"
        + "\n".join(init_lines)
        + "\n\nGoal:\n"
        + "\n".join(goal_lines)
    )


_NL_PLAN_PROMPT = """\
{context}

---
Problem:
{problem}

Write a plan as a numbered list of natural-language instructions that
transforms the initial state into one satisfying the goal. One action per line.
"""

_TRANSLATE_PROMPT = """\
Translate this natural-language plan into a sequence of PDDL actions.

Available actions (name and parameters):
{signatures}

Natural-language plan:
{nl_plan}

Respond with ONLY the action sequence, one per line:
  (action-name arg1 arg2 ...)
No markdown, no commentary.
"""

_RETRY_SUFFIX = """\

Your previous PDDL was invalid. Error: {error}
Respond with ONLY the corrected action sequence.
"""


def _action_signatures(schema: DomainSchema) -> str:
    """One ``name(param: type, ...)`` line per action, for the translator."""
    return "\n".join(f"  {_action_signature(n, a)}" for n, a in schema.actions.items())


def evaluate_apb_basic_plan(
    schema: DomainSchema,
    problem: ProblemSpec,
    nl_domain: NLDomain,
    llm_call: LLMCall,
    max_retries: int = 3,
) -> TrialResult:
    """Run APB basic mode: NL plan, then translate to PDDL, then validate.

    Each attempt writes an NL plan and translates it to a PDDL action sequence;
    the sequence is checked structurally, by type, and by forward simulation,
    with a feedback retry on the translation exactly like the other pipelines
    (so the retry budget is comparable across arms).

    :param schema: The domain schema to validate against.
    :param problem: The problem instance to solve.
    :param nl_domain: The generated NL domain encoding (context).
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    plan_prompt = _NL_PLAN_PROMPT.format(
        context=nl_domain.text,
        problem=_render_problem_nl(problem, schema, nl_domain.predicate_templates),
    )
    nl_plan = llm_call(plan_prompt)
    signatures = _action_signatures(schema)
    base_translate = _TRANSLATE_PROMPT.format(signatures=signatures, nl_plan=nl_plan)

    structural_valid = type_valid = plan_valid = False
    error_msg: Optional[str] = None
    raw = ""
    output_tokens = count_tokens(nl_plan)

    for attempt in range(max_retries + 1):
        prompt = base_translate
        if attempt > 0:
            prompt = base_translate + _RETRY_SUFFIX.format(error=error_msg)
        raw = llm_call(prompt)
        output_tokens += count_tokens(raw)

        steps, error_msg = _parse_pddl_plan(raw)
        if steps is None:
            structural_valid = type_valid = plan_valid = False
            continue
        structural_valid = True

        type_error = _typecheck_pddl_steps(steps, schema)
        if type_error:
            type_valid = plan_valid = False
            error_msg = type_error
            continue
        type_valid = True

        ok, sim_error = simulate_plan(schema, problem, steps)
        if not ok:
            plan_valid = False
            error_msg = sim_error
            continue
        plan_valid = True
        error_msg = None
        break

    return TrialResult(
        structural_valid=structural_valid,
        type_valid=type_valid,
        plan_valid=plan_valid,
        n_retries=max(0, attempt),  # type: ignore[possibly-undefined]
        context_tokens=count_tokens(nl_domain.text),
        output_tokens=output_tokens,
        error_message=error_msg,
        raw_output=raw,
    )
