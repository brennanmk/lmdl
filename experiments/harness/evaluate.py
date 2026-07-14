"""
Plan generation evaluators for LMDL vs PDDL comparison.

evaluate_lmdl_plan()  -- LLM outputs a JSON action sequence; validated with
                         type checking and forward simulation.
evaluate_pddl_plan()  -- LLM outputs a PDDL action sequence; validated with
                         arity checking and forward simulation.

Both accept an injected llm_call so any model (OpenAI, Anthropic, mock) works.
Each implements a validation+feedback loop up to max_retries.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from lmdl import prompts
from lmdl.nl import problem_nl
from lmdl.schema import ActionSpec, DomainSchema, ProblemSpec
from experiments.harness.context import ContextResult, count_tokens
from experiments.harness.metrics import TrialResult
from experiments.harness.simulate import simulate_plan

LLMCall = Callable[[str], str]


# The output-format spec is appended from lmdl.prompts after formatting so
# its JSON braces never pass through str.format.
_LMDL_PLAN_TASK = """\
{context}

---
Problem:
{problem}

Available actions:
{action_signatures}

"""

# llm_call is stateless (one message, no history), so the retry prompt must
# restate the full task alongside the failed attempt and its error.
_LMDL_RETRY_PROMPT = """\
{base}

Your previous plan:
{previous}

It was invalid. Error: {error}

Fix the plan and respond with ONLY the corrected JSON array.
"""


def evaluate_lmdl_plan(
    schema: DomainSchema,
    problem: ProblemSpec,
    context: ContextResult,
    llm_call: LLMCall,
    max_retries: int = 3,
) -> TrialResult:
    """Ask the LLM to generate a JSON plan and validate it three ways:
    structural (JSON parses + action names exist), type (param types match
    schema), and plan (forward simulation reaches the goal).

    :param schema: The domain schema to validate against.
    :param problem: The problem instance to solve.
    :param context: The domain context to prompt with.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    base_prompt = (
        _LMDL_PLAN_TASK.format(
            context=context.text,
            problem=problem_nl(problem, schema),
            action_signatures=_lmdl_action_signatures(schema),
        )
        + prompts.PLAN_INSTRUCTION
        + "\n"
        + prompts.PLAN_OUTPUT_FORMAT
    )
    prompt = base_prompt

    structural_valid = type_valid = plan_valid = False
    error_msg: Optional[str] = None
    raw = ""
    output_tokens = 0

    for attempt in range(max_retries + 1):
        if attempt > 0:
            prompt = _LMDL_RETRY_PROMPT.format(
                base=base_prompt, previous=raw, error=error_msg
            )

        raw = llm_call(prompt)
        output_tokens = count_tokens(raw)

        steps, error_msg = _parse_lmdl_plan(raw)
        if steps is None:
            structural_valid = type_valid = plan_valid = False
            continue

        structural_valid = True

        type_error = _typecheck_lmdl_steps(steps, schema)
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
        context_tokens=context.token_count,
        output_tokens=output_tokens,
        error_message=error_msg,
        raw_output=raw,
    )


def _lmdl_action_signatures(schema: DomainSchema) -> str:
    """List the schema's action signatures for the prompt.

    :param schema: The domain schema.
    :returns: One ``name(param: type, ...)`` line per action.
    """
    lines = []
    for name, action in schema.actions.items():
        sig = ", ".join(f"{p.name}: {p.type}" for p in action.params)
        lines.append(f"  {name}({sig})")
    return "\n".join(lines)


def _parse_lmdl_plan(raw: str) -> Tuple[Optional[List[Dict]], Optional[str]]:
    """Extract a JSON array from the LLM response and normalize to step dicts.

    :param raw: The LLM's response text.
    :returns: The steps as ``{"action": ..., "bindings": ...}`` dicts and
        ``None``, or ``None`` and an error message.
    """
    text = re.sub(r"```(?:json)?\s*", "", raw).strip()
    # Find the outermost [...]
    m = re.search(r"\[", text)
    if m is None:
        return None, "no JSON array found in response"
    depth = 0
    for i in range(m.start(), len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                array_text = text[m.start() : i + 1]
                break
    else:
        return None, "unbalanced JSON array"

    try:
        steps = json.loads(array_text)
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {e}"

    if not isinstance(steps, list):
        return None, "expected a JSON array"

    normalized = []
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            return None, f"step {idx + 1}: expected an object"
        action = step.get("action")
        params = step.get("params", {})
        if not isinstance(action, str):
            return None, f"step {idx + 1}: missing 'action' string"
        if not isinstance(params, dict):
            return None, f"step {idx + 1}: 'params' must be an object"
        normalized.append({"action": action, "bindings": params})

    return normalized, None


def _lookup_action(schema: DomainSchema, name: str) -> Tuple[str, Optional[ActionSpec]]:
    """Resolve an action name case-insensitively (PDDL names are
    case-insensitive; APB domain files use e.g. LOAD-TRUCK).

    :param schema: The domain schema to look in.
    :param name: The action name as the LLM wrote it.
    :returns: The canonical name and the action, or the lowercased name and
        ``None`` when unknown.
    """
    if name in schema.actions:
        return name, schema.actions[name]
    lower = name.lower()
    return lower, schema.actions.get(lower)


def _typecheck_lmdl_steps(steps: List[Dict], schema: DomainSchema) -> Optional[str]:
    """Check step action names and parameter bindings against the schema.

    :param steps: The normalized plan steps; action names are canonicalized
        in place.
    :param schema: The domain schema to validate against.
    :returns: An error message, or ``None`` when all steps check out.
    """
    for i, step in enumerate(steps):
        name, action = _lookup_action(schema, step["action"])
        bindings = step["bindings"]
        if action is None:
            return f"step {i + 1}: unknown action {name!r}"
        step["action"] = name
        expected_params = {p.name: p.type for p in action.params}
        for pname, ptype in expected_params.items():
            if pname not in bindings:
                return f"step {i + 1} ({name}): missing param {pname!r}"
        for pname in bindings:
            if pname not in expected_params:
                return f"step {i + 1} ({name}): unexpected param {pname!r}"
    return None


_PDDL_PLAN_PROMPT = """\
{context}

---
{pddl_problem}

Generate a plan as a sequence of PDDL actions, one per line:
  (action-name arg1 arg2 ...)

Respond with ONLY the action sequence, no markdown, no commentary.
"""

_PDDL_RETRY_PROMPT = """\
{base}

Your previous plan:
{previous}

It was invalid. Error: {error}

Respond with ONLY the corrected action sequence.
"""


def evaluate_pddl_plan(
    pddl_problem_path: Path,
    schema: DomainSchema,
    problem: ProblemSpec,
    context: ContextResult,
    llm_call: LLMCall,
    max_retries: int = 3,
) -> TrialResult:
    """Ask the LLM to generate a PDDL action sequence and validate it.

    :param pddl_problem_path: The PDDL problem file included in the prompt.
    :param schema: The domain schema to validate against.
    :param problem: The problem instance, for forward simulation.
    :param context: The domain context to prompt with.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    base_prompt = _PDDL_PLAN_PROMPT.format(
        context=context.text,
        pddl_problem=pddl_problem_path.read_text().strip(),
    )
    prompt = base_prompt

    structural_valid = type_valid = plan_valid = False
    error_msg: Optional[str] = None
    raw = ""
    output_tokens = 0

    for attempt in range(max_retries + 1):
        if attempt > 0:
            prompt = _PDDL_RETRY_PROMPT.format(
                base=base_prompt, previous=raw, error=error_msg
            )

        raw = llm_call(prompt)
        output_tokens = count_tokens(raw)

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
        context_tokens=context.token_count,
        output_tokens=output_tokens,
        error_message=error_msg,
        raw_output=raw,
    )


def _parse_pddl_plan(raw: str) -> Tuple[Optional[List[Dict]], Optional[str]]:
    """Parse a PDDL plan: lines like '(pick-up object_0)' or 'pick-up object_0'.

    :param raw: The LLM's response text.
    :returns: The raw steps as ``{"_action": ..., "_args": ...}`` dicts and
        ``None``, or ``None`` and an error message.
    """
    text = re.sub(r"```(?:pddl|lisp)?\s*", "", raw).strip()
    steps = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        line = line.strip("()")
        parts = line.split()
        if not parts:
            continue
        steps.append({"_action": parts[0], "_args": parts[1:]})

    if not steps:
        return None, "no action steps found"
    return steps, None


def _typecheck_pddl_steps(steps: List[Dict], schema: DomainSchema) -> Optional[str]:
    """Check action names and arity; bind positional args by param order.

    :param steps: The raw parsed steps; rewritten in place to the normalized
        ``{"action": ..., "bindings": ...}`` form ``simulate_plan`` expects.
    :param schema: The domain schema to validate against.
    :returns: An error message, or ``None`` when all steps check out.
    """
    normalized = []
    for i, step in enumerate(steps):
        name, action = _lookup_action(schema, step["_action"])
        args = step["_args"]
        if action is None:
            return f"step {i + 1}: unknown action {name!r}"
        if len(args) != len(action.params):
            return (
                f"step {i + 1} ({name}): expected {len(action.params)} args, "
                f"got {len(args)}"
            )
        step["action"] = name
        step["bindings"] = {p.name: args[j] for j, p in enumerate(action.params)}
        normalized.append(step)

    # Replace raw steps in-place so simulate_plan sees normalized form
    steps.clear()
    steps.extend(normalized)
    return None
