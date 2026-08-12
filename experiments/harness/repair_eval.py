"""
LLM repair evaluators: fix a broken domain, in LMDL vs in PDDL.

Given a :class:`~experiments.harness.repair.RepairInstance`, present the broken
domain plus the evidence problems that expose its bugs, and ask the model to
return a corrected domain -- as LMDL JSON (``evaluate_lmdl_repair``) or as PDDL
(``evaluate_pddl_repair``). The two arms carry the *same* injected defects; the
only variable is the representation the model reasons and edits in.

Both parse the reply back into a :class:`~lmdl.schema.DomainSchema` (LMDL via
``load_domain_schema`` equivalents, PDDL via ``domain_from_pddl``) and score it
with the LLM-free machinery in experiments.harness.repair: a precision / recall
/ spurious-edit breakdown at the atom level plus behavioral equivalence over
the held-out suite. Parse failure is a real outcome (structurally invalid
repair), recorded rather than retried away, mirroring the plan/generation
evaluators. ``llm_call`` is injected, so a mock drives the tests.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Callable, Optional

from lmdl.nl import problem_nl
from lmdl.pddl import _action_blocks, action_from_pddl, build_domain, domain_from_pddl
from lmdl.schema import (
    DomainSchema,
    PredicateSpec,
    PrimitiveRegistry,
    ActionSpec,
    dumps_domain_schema,
)
from experiments.harness.context import count_tokens
from experiments.harness.repair import (
    RepairInstance,
    behavioral_equivalence,
    score_repair,
)

LLMCall = Callable[[str], str]


@dataclass
class RepairTrial:
    """Outcome of one LLM domain-repair attempt."""

    arm: str  # "lmdl" | "pddl"
    granularity: str  # "full" (regenerate domain) | "targeted" (edit action(s))
    structural_valid: bool  # the reply parsed back into a domain
    recall: float  # fraction of injected defects fixed
    precision: float  # fraction of the model's edits that were correct
    spurious_edits: int  # loci touched that were never broken (collateral)
    exact_match: bool  # reproduced the reference domain exactly
    behaviorally_equiv: bool  # matches the reference on the held-out suite
    coverage_checks: int  # ground-action comparisons behind the verdict
    n_defects: int  # how many defects were injected
    input_tokens: int  # tokens in the prompt
    output_tokens: int  # tokens in the reply
    error_message: Optional[str] = None


_EVIDENCE_INTRO = """\
The action model below has one or more bugs: some action's preconditions or
effects are wrong. The following problems expose the bug(s) -- the model
misbehaves on them (an action applies when it should not, or produces the
wrong state).
"""

_LMDL_REPAIR_PROMPT = """\
{intro}
Broken domain (LMDL JSON):
{broken}

Failing problems:
{evidence}
{localization}
Return ONLY the corrected domain as a JSON object with the same shape:
  {{"sorts": [...], "predicates": {{...}}, "actions": {{...}}}}
Fix the bug(s) and change nothing else.
"""

_PDDL_REPAIR_PROMPT = """\
{intro}
Broken domain (PDDL):
{broken}

Failing problems:
{evidence}
{localization}
Return ONLY the corrected PDDL domain. Fix the bug(s) and change nothing else.
"""

_LMDL_TARGETED_PROMPT = """\
{intro}
Broken domain (LMDL JSON):
{broken}

Failing problems:
{evidence}
{localization}
Return ONLY the corrected action definition(s) you change, as a JSON object
mapping each changed action name to its full spec:
  {{"<action_name>": {{"params": [...], "pre": [...], "add": [...], "delete": [...]}}}}
Do not return the whole domain -- only the action(s) you change.
"""

_PDDL_TARGETED_PROMPT = """\
{intro}
Broken domain (PDDL):
{broken}

Failing problems:
{evidence}
{localization}
Return ONLY the corrected (:action ...) block(s) you change, nothing else --
not the whole domain.
"""


def _evidence_text(instance: RepairInstance) -> str:
    """Render the evidence problems as NL via the reference templates.

    :param instance: The repair instance whose evidence to render.
    :returns: The evidence problems as text, or a note when there are none.
    """
    if not instance.evidence:
        return "(none provided)"
    return "\n\n".join(problem_nl(p, instance.reference) for p in instance.evidence)


def _localization_hint(instance: RepairInstance, give_locus: bool) -> str:
    """Optionally name the buggy action(s) -- the repair-given-locus condition.

    :param instance: The repair instance.
    :param give_locus: Whether to reveal which actions are broken.
    :returns: A hint line, or the empty string.
    """
    if not give_locus:
        return ""
    return f"\nThe bug(s) are in: {', '.join(instance.broken_actions())}.\n"


def evaluate_lmdl_repair(
    instance: RepairInstance,
    llm_call: LLMCall,
    rng: random.Random,
    give_locus: bool = False,
    granularity: str = "full",
) -> RepairTrial:
    """Ask the model to repair the domain as LMDL and score the result.

    :param instance: The broken domain plus its evidence/held-out problems.
    :param llm_call: One prompt in, one completion out; stateless.
    :param rng: Randomness for the behavioral-equivalence sampling.
    :param give_locus: Reveal the buggy action names (repair-given-locus arm).
    :param granularity: ``"full"`` regenerates the whole domain; ``"targeted"``
        returns only the changed action(s), which are spliced onto the broken
        domain (small, constant output -- isolates output-side drift).
    :returns: The scored trial.
    """
    if granularity == "targeted":
        prompt = _LMDL_TARGETED_PROMPT.format(
            intro=_EVIDENCE_INTRO,
            broken=dumps_domain_schema(instance.broken),
            evidence=_evidence_text(instance),
            localization=_localization_hint(instance, give_locus),
        )
        raw = llm_call(prompt)
        repaired, err = _apply_lmdl_patch(instance.broken, raw)
    else:
        prompt = _LMDL_REPAIR_PROMPT.format(
            intro=_EVIDENCE_INTRO,
            broken=dumps_domain_schema(instance.broken),
            evidence=_evidence_text(instance),
            localization=_localization_hint(instance, give_locus),
        )
        raw = llm_call(prompt)
        repaired, err = _parse_lmdl_domain(raw)
    return _score(instance, "lmdl", granularity, repaired, err, prompt, raw, rng)


def evaluate_pddl_repair(
    instance: RepairInstance,
    llm_call: LLMCall,
    rng: random.Random,
    give_locus: bool = False,
    granularity: str = "full",
) -> RepairTrial:
    """Ask the model to repair the domain as PDDL and score the result.

    :param instance: The broken domain plus its evidence/held-out problems.
    :param llm_call: One prompt in, one completion out; stateless.
    :param rng: Randomness for the behavioral-equivalence sampling.
    :param give_locus: Reveal the buggy action names (repair-given-locus arm).
    :param granularity: ``"full"`` regenerates the whole domain; ``"targeted"``
        returns only the changed ``(:action ...)`` block(s).
    :returns: The scored trial.
    """
    if granularity == "targeted":
        prompt = _PDDL_TARGETED_PROMPT.format(
            intro=_EVIDENCE_INTRO,
            broken=build_domain(instance.broken),
            evidence=_evidence_text(instance),
            localization=_localization_hint(instance, give_locus),
        )
        raw = llm_call(prompt)
        repaired, err = _apply_pddl_patch(instance.broken, raw)
    else:
        prompt = _PDDL_REPAIR_PROMPT.format(
            intro=_EVIDENCE_INTRO,
            broken=build_domain(instance.broken),
            evidence=_evidence_text(instance),
            localization=_localization_hint(instance, give_locus),
        )
        raw = llm_call(prompt)
        repaired, err = _parse_pddl_domain(raw)
    return _score(instance, "pddl", granularity, repaired, err, prompt, raw, rng)


def _score(
    instance: RepairInstance,
    arm: str,
    granularity: str,
    repaired: Optional[DomainSchema],
    err: Optional[str],
    prompt: str,
    raw: str,
    rng: random.Random,
) -> RepairTrial:
    """Turn a parsed (or failed) repair into a scored trial.

    :param instance: The repair instance.
    :param arm: Which representation arm produced the repair.
    :param repaired: The parsed repaired domain, or ``None`` on parse failure.
    :param err: The parse error, if any.
    :param prompt: The prompt sent (for token counting).
    :param raw: The raw reply (for token counting).
    :param rng: Randomness for behavioral equivalence.
    :returns: The scored trial.
    """
    n_defects = sum(len(d.loci) for d in instance.defects)
    if repaired is None:
        return RepairTrial(
            arm=arm,
            granularity=granularity,
            structural_valid=False,
            recall=0.0,
            precision=0.0,
            spurious_edits=0,
            exact_match=False,
            behaviorally_equiv=False,
            coverage_checks=0,
            n_defects=n_defects,
            input_tokens=count_tokens(prompt),
            output_tokens=count_tokens(raw),
            error_message=err,
        )
    s = score_repair(instance.reference, instance.broken, repaired)
    equiv, checks = behavioral_equivalence(
        instance.reference, repaired, instance.heldout or instance.evidence, rng
    )
    return RepairTrial(
        arm=arm,
        granularity=granularity,
        structural_valid=True,
        recall=s.recall,
        precision=s.precision,
        spurious_edits=s.spurious_edits,
        exact_match=s.exact_match,
        behaviorally_equiv=equiv,
        coverage_checks=checks,
        n_defects=s.n_true_defects,
        input_tokens=count_tokens(prompt),
        output_tokens=count_tokens(raw),
        error_message=None,
    )


def _extract_json_object(raw: str) -> tuple[Optional[dict], Optional[str]]:
    """Extract the first balanced JSON object from a reply (fence-tolerant).

    :param raw: The model's reply.
    :returns: ``(obj, None)`` or ``(None, error)``.
    """
    text = re.sub(r"```(?:json)?\s*", "", raw).strip()
    start = text.find("{")
    if start < 0:
        return None, "no JSON object found"
    depth = 0
    end = -1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        return None, "unbalanced JSON object"
    try:
        return json.loads(text[start:end]), None
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {e}"


def _parse_lmdl_domain(raw: str) -> tuple[Optional[DomainSchema], Optional[str]]:
    """Parse a full LMDL JSON domain object from a model reply.

    Mirrors ``lmdl.schema.load_domain_schema`` but reads from a string and
    tolerates markdown fencing / surrounding prose.

    :param raw: The model's reply.
    :returns: ``(schema, None)`` or ``(None, error)``.
    """
    data, err = _extract_json_object(raw)
    if data is None:
        return None, err
    try:
        registry = PrimitiveRegistry(sorts=list(data.get("sorts", [])))
        predicates = {
            name: PredicateSpec.model_validate({"name": name, **spec})
            for name, spec in data.get("predicates", {}).items()
        }
        actions = {
            name: ActionSpec.model_validate({"name": name, **spec})
            for name, spec in data.get("actions", {}).items()
        }
    except Exception as e:  # pydantic ValidationError and friends
        return None, f"schema validation error: {e}"
    return DomainSchema(registry=registry, predicates=predicates, actions=actions), None


def _apply_lmdl_patch(
    broken: DomainSchema, raw: str
) -> tuple[Optional[DomainSchema], Optional[str]]:
    """Apply a targeted LMDL action patch onto the broken domain.

    The reply is a JSON object mapping each changed action name to its full
    spec. Only those actions are replaced, so untouched actions cannot be
    corrupted -- output is small and constant, isolating output-side drift.

    :param broken: The domain the model was asked to fix.
    :param raw: The model's reply (a name-keyed action object).
    :returns: ``(repaired_schema, None)`` or ``(None, error)``.
    """
    data, err = _extract_json_object(raw)
    if data is None:
        return None, err
    if not isinstance(data, dict) or not data:
        return None, "expected a non-empty object of action definitions"
    try:
        repaired = broken.model_copy(deep=True)
        for name, spec in data.items():
            repaired.actions[name] = ActionSpec.model_validate({"name": name, **spec})
    except Exception as e:
        return None, f"action patch validation error: {e}"
    return repaired, None


def _apply_pddl_patch(
    broken: DomainSchema, raw: str
) -> tuple[Optional[DomainSchema], Optional[str]]:
    """Apply a targeted PDDL action patch onto the broken domain.

    The reply is one or more ``(:action ...)`` blocks; each replaces the
    same-named action in a copy of the broken domain.

    :param broken: The domain the model was asked to fix.
    :param raw: The model's reply (one or more action blocks).
    :returns: ``(repaired_schema, None)`` or ``(None, error)``.
    """
    text = re.sub(r"```(?:pddl|lisp)?\s*", "", raw).strip()
    blocks = _action_blocks(text)
    if not blocks:
        return None, "no (:action ...) block found"
    try:
        repaired = broken.model_copy(deep=True)
        for block in blocks:
            action = action_from_pddl(block)
            repaired.actions[action.name] = action
    except Exception as e:
        return None, f"PDDL action parse error: {e}"
    return repaired, None


def _parse_pddl_domain(raw: str) -> tuple[Optional[DomainSchema], Optional[str]]:
    """Parse a PDDL domain from a model reply into a DomainSchema.

    :param raw: The model's reply.
    :returns: ``(schema, None)`` or ``(None, error)``.
    """
    text = re.sub(r"```(?:pddl|lisp)?\s*", "", raw).strip()
    start = text.find("(define")
    if start < 0:
        return None, "no (define ...) domain found"
    try:
        return domain_from_pddl(text[start:]), None
    except Exception as e:
        return None, f"PDDL parse error: {e}"
