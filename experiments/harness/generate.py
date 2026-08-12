"""
Domain-fragment generation evaluators for LMDL vs PDDL comparison.

Where evaluate.py measures plan generation, this module measures whether an
LLM can author the domain itself::

  evaluate_lmdl_action()      -- generate a held-out action as LMDL JSON
  evaluate_pddl_action()      -- generate a held-out action as a PDDL block
  evaluate_lmdl_predicates()  -- generate the predicate declarations as JSON
  evaluate_pddl_predicates()  -- generate them as a (:predicates ...) block

  evaluate_lmdl_structured_action() / evaluate_lmdl_structured_predicates()
      -- the same LMDL tasks with provider-side constrained decoding
         (structured output): because LMDL's canonical form is pydantic,
         the response format can be enforced at generation time, which PDDL
         text cannot. Prompts are identical to the free-text LMDL arm so the
         decoding constraint is the only variable; the validation ladder
         still *measures* structural validity rather than assuming it.

Action task: the domain context is presented with one action removed (see the
``exclude_action`` hooks in experiments.harness.context) and the LLM must define
it from its name and NL description. Predicate task: the LLM gets only the
sorts and each predicate's NL description and must produce the declarations.

Each arm is validated against ground truth *in its own format*: the LMDL arm
against the ``*.lmdl.json`` schema, the PDDL arm against the benchmark
``domain.pddl``. This matters because the two encodings are not atom-identical
(e.g. APB's logistics PDDL is untyped STRIPS with unary type-guard predicates
OBJ/TRUCK/... where the LMDL schema uses sorts).

Validation ladder, mirroring the plan experiments::

  structural_valid  -- output parses (JSON -> pydantic / PDDL block -> parser)
  type_valid        -- atoms reference known predicates with correct arity and
                       only bound parameters; declared sorts exist
  semantic_valid    -- equivalent to the reference definition (actions: up to
                       parameter renaming; predicates: names, arities, types)

Both accept an injected llm_call so any model (OpenAI, Anthropic, mock) works,
with a validation+feedback loop up to max_retries. Semantic feedback is kept
generic so the ground truth never leaks into the retry prompt.
"""

from __future__ import annotations

import json
import re
from itertools import permutations
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple, Type

from pydantic import BaseModel, ValidationError

from lmdl import prompts
from lmdl.pddl import (
    action_from_pddl,
    domain_types_from_pddl,
    extract_action_pddl,
    predicates_from_pddl,
)
from lmdl.schema import ActionSpec, DomainSchema, PredicateSpec
from experiments.harness.context import ContextResult, count_tokens
from experiments.harness.metrics import GenerationResult

LLMCall = Callable[[str], str]

# A structured call takes the prompt and the pydantic response format the
# provider must constrain decoding to, and returns the raw JSON text (so the
# evaluators still record and re-validate what actually came back).
StructuredLLMCall = Callable[[str, Type[BaseModel]], str]

# Types treated as "unspecified" when comparing parameter/argument types:
# untyped PDDL defaults to "object", the LMDL pydantic default is "entity".
_DEFAULT_TYPES = {"object", "entity", ""}

# llm_call is stateless (one message, no history), so the retry prompt must
# restate the full task alongside the failed attempt and its error.
_RETRY_PROMPT = """\
{base}

Your previous answer:
{previous}

It was invalid. Error: {error}

Fix it and respond with ONLY the corrected {artifact}.
"""

# Generic semantic feedback -- must not leak the reference definition.
_ACTION_SEMANTIC_ERROR = (
    "the action's preconditions and effects do not correctly implement the "
    "described behavior"
)


# Output-format specs are appended from lmdl.prompts after formatting so
# their JSON braces never pass through str.format.
_LMDL_ACTION_TASK = """\
{context}

---
This domain has one more action that is not listed above:

Name: {name}
Description: {description}

"""

_PDDL_ACTION_PROMPT = """\
{context}

---
This domain has one more action that is not shown above:

Name: {name}
Description: {description}

Define this action as a PDDL action block:
  (:action {name}
    :parameters (...)
    :precondition (and ...)
    :effect (and ...))

Respond with ONLY the PDDL action block, no markdown, no commentary.
"""


def evaluate_lmdl_action(
    schema: DomainSchema,
    action_name: str,
    context: ContextResult,
    llm_call: LLMCall,
    max_retries: int = 3,
) -> GenerationResult:
    """Ask the LLM to define a held-out action as LMDL JSON.

    :param schema: The domain schema; supplies the ground truth, the NL
        description, and the predicate/sort universe for type checking.
    :param action_name: The held-out action to reconstruct.
    :param context: The domain context; should be
        ``lmdl_domain_context(schema, exclude_action=action_name)`` so the target
        definition is not in the prompt.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    truth = schema.actions[action_name]
    base_prompt = (
        _LMDL_ACTION_TASK.format(
            context=context.text,
            name=action_name,
            description=truth.description,
        )
        + prompts.ACTION_INSTRUCTION
        + "\n"
        + prompts.ACTION_OUTPUT_FORMAT
    )
    return _generation_loop(
        base_prompt=base_prompt,
        artifact="JSON object",
        parse=lambda raw: _parse_lmdl_action(raw, action_name),
        typecheck=lambda a: _typecheck_action(
            a, schema.predicates, sorts=set(schema.registry.sorts)
        ),
        semantic=lambda a: (
            None if _actions_equivalent(a, truth) else _ACTION_SEMANTIC_ERROR
        ),
        llm_call=llm_call,
        max_retries=max_retries,
        context_tokens=context.token_count,
    )


def evaluate_pddl_action(
    schema: DomainSchema,
    action_name: str,
    context: ContextResult,
    reference_pddl_path: Path,
    llm_call: LLMCall,
    max_retries: int = 3,
) -> GenerationResult:
    """Ask the LLM to define a held-out action as a PDDL block.

    The NL description comes from the LMDL schema (PDDL files carry no
    descriptions) so both arms see the same spec.

    :param schema: The domain schema supplying the action's NL description.
    :param action_name: The held-out action to reconstruct.
    :param context: The domain presentation with the action removed -- e.g.
        ``pddl_raw_context(path, exclude_action=...)`` or APB's in-process NL
        encoding via ``apb.nl_domain_context(nl, schema, exclude_action=...)``.
    :param reference_pddl_path: The benchmark domain file supplying the
        ground-truth action block and the predicate/type universe.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    :raises ValueError: If the action is absent from the reference domain.
    """
    ref_text = reference_pddl_path.read_text()
    truth_block = extract_action_pddl(ref_text, action_name)
    if truth_block is None:
        raise ValueError(f"action {action_name!r} not found in {reference_pddl_path}")
    truth = action_from_pddl(truth_block)
    predicates = predicates_from_pddl(ref_text)
    types = domain_types_from_pddl(ref_text)  # None for untyped domains

    base_prompt = _PDDL_ACTION_PROMPT.format(
        context=context.text,
        name=action_name,
        description=schema.actions[action_name].description,
    )
    return _generation_loop(
        base_prompt=base_prompt,
        artifact="PDDL action block",
        parse=_parse_pddl_action,
        typecheck=lambda a: _typecheck_action(
            a, predicates, sorts=set(types) if types is not None else None
        ),
        semantic=lambda a: (
            None if _actions_equivalent(a, truth) else _ACTION_SEMANTIC_ERROR
        ),
        llm_call=llm_call,
        max_retries=max_retries,
        context_tokens=context.token_count,
    )


def _parse_lmdl_action(raw: str, action_name: str) -> ActionSpec:
    """Parse an LLM response as an LMDL JSON action definition.

    :param raw: The LLM's response text.
    :param action_name: The target action name, stamped onto the result.
    :returns: The validated action.
    :raises ValueError: If no JSON object is found or validation fails.
    """
    obj = _extract_json_object(raw)
    try:
        return ActionSpec.model_validate({**obj, "name": action_name})
    except ValidationError as e:
        raise ValueError(_first_pydantic_error(e))


def _parse_pddl_action(raw: str) -> ActionSpec:
    """Parse an LLM response as a PDDL action block.

    :param raw: The LLM's response text; markdown fences are stripped.
    :returns: The parsed action.
    :raises ValueError: If no well-formed ``(:action ...)`` block is found.
    """
    text = re.sub(r"```(?:pddl|lisp)?\s*", "", raw)
    return action_from_pddl(text)


def _typecheck_action(
    action: ActionSpec,
    predicates: Dict[str, PredicateSpec],
    sorts: Optional[Set[str]],
) -> Optional[str]:
    """Check sorts, predicate existence, arity, and variable binding.

    :param action: The generated action to check.
    :param predicates: The predicate universe of the target format.
    :param sorts: The declared sorts, or ``None`` to skip the parameter-type
        check (untyped PDDL domains).
    :returns: An error message, or ``None`` when the action checks out.
    """
    declared = {p.name for p in action.params}
    if sorts is not None:
        allowed = sorts | _DEFAULT_TYPES
        for p in action.params:
            if p.type not in allowed:
                return f"param {p.name!r}: unknown sort {p.type!r}"
    for section, atoms in (
        ("pre", action.pre),
        ("add", action.add),
        ("delete", action.delete),
    ):
        for t in atoms:
            pred = predicates.get(t[0])
            if pred is None:
                return f"{section}: unknown predicate {t[0]!r}"
            if len(t) - 1 != len(pred.args):
                return (
                    f"{section} ({t[0]}): expected {len(pred.args)} args, "
                    f"got {len(t) - 1}"
                )
            for v in t[1:]:
                if v not in declared:
                    return f"{section} ({t[0]}): variable {v!r} is not a parameter"
    return None


def _actions_equivalent(action: ActionSpec, truth: ActionSpec) -> bool:
    """Decide whether a generated action is equivalent to the reference.

    Compares pre/add/delete as sets under every parameter bijection, so
    parameter names, parameter order, and atom order don't matter. Parameter
    types must agree under the bijection except where either side leaves the
    type unspecified (untyped PDDL).

    :param action: The generated action.
    :param truth: The reference action in the same format.
    :returns: True when some parameter bijection maps ``action`` onto ``truth``.
    """
    n = len(action.params)
    if n != len(truth.params):
        return False
    truth_sets = tuple(
        frozenset(map(tuple, atoms)) for atoms in (truth.pre, truth.add, truth.delete)
    )
    for perm in permutations(range(n)):
        if not all(
            _types_compatible(action.params[i].type, truth.params[perm[i]].type)
            for i in range(n)
        ):
            continue
        mapping = {action.params[i].name: truth.params[perm[i]].name for i in range(n)}
        renamed = tuple(
            frozenset((t[0],) + tuple(mapping.get(v, v) for v in t[1:]) for t in atoms)
            for atoms in (action.pre, action.add, action.delete)
        )
        if renamed == truth_sets:
            return True
    return False


def _types_compatible(a: str, b: str) -> bool:
    """Whether two declared types agree, treating defaults as wildcards.

    :param a: One declared type.
    :param b: The other declared type.
    :returns: True when the types match or either is unspecified.
    """
    return a in _DEFAULT_TYPES or b in _DEFAULT_TYPES or a == b


_LMDL_PREDICATES_TASK = """\
A planning domain uses these object sorts: {sorts}

Its world state is described by these predicates:
{descriptions}

"""

_PDDL_PREDICATES_PROMPT = """\
A planning domain uses these object sorts: {sorts}

Its world state is described by these predicates:
{descriptions}

Declare these predicates as a PDDL (:predicates ...) block:
  (:predicates
    (<name> ?<arg> - <sort> ...)
    ...)

A predicate with no arguments is declared as (<name>).
Respond with ONLY the (:predicates ...) block, no markdown, no commentary.
"""


def evaluate_lmdl_predicates(
    schema: DomainSchema,
    llm_call: LLMCall,
    max_retries: int = 3,
) -> GenerationResult:
    """Ask the LLM to declare the domain's predicates as LMDL JSON, given
    only the sorts and each predicate's NL description.

    :param schema: The domain schema; supplies the task input and the ground
        truth.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    base_prompt = (
        _LMDL_PREDICATES_TASK.format(
            sorts=", ".join(schema.registry.sorts),
            descriptions=_predicate_descriptions(schema),
        )
        + prompts.PREDICATES_INSTRUCTION
        + "\n"
        + prompts.PREDICATES_OUTPUT_FORMAT
    )
    return _generation_loop(
        base_prompt=base_prompt,
        artifact="JSON object",
        parse=_parse_lmdl_predicates,
        typecheck=lambda preds: _typecheck_predicates(
            preds, set(schema.registry.sorts)
        ),
        semantic=lambda preds: _predicates_mismatch(preds, schema.predicates),
        llm_call=llm_call,
        max_retries=max_retries,
        context_tokens=count_tokens(base_prompt),
    )


def evaluate_pddl_predicates(
    schema: DomainSchema,
    reference_pddl_path: Path,
    llm_call: LLMCall,
    max_retries: int = 3,
) -> GenerationResult:
    """Ask the LLM to declare the domain's predicates as a PDDL block.

    The task input (sorts + NL descriptions) is identical to the LMDL arm and
    covers the schema's predicates; ground truth is the reference PDDL's
    ``(:predicates ...)`` block restricted to those names, so encoding
    artifacts like logistics' unary type-guard predicates are not demanded.

    :param schema: The domain schema supplying the task input.
    :param reference_pddl_path: The benchmark domain file supplying the
        ground-truth declarations and the type universe.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    :raises ValueError: If a schema predicate is absent from the reference
        domain.
    """
    ref_text = reference_pddl_path.read_text()
    ref_predicates = predicates_from_pddl(ref_text)
    missing = [n for n in schema.predicates if n not in ref_predicates]
    if missing:
        raise ValueError(f"schema predicates {missing} not in {reference_pddl_path}")
    truth = {n: ref_predicates[n] for n in schema.predicates}
    types = domain_types_from_pddl(ref_text)

    base_prompt = _PDDL_PREDICATES_PROMPT.format(
        sorts=", ".join(schema.registry.sorts),
        descriptions=_predicate_descriptions(schema),
    )
    return _generation_loop(
        base_prompt=base_prompt,
        artifact="(:predicates ...) block",
        parse=_parse_pddl_predicates,
        typecheck=lambda preds: _typecheck_predicates(
            preds, set(types) if types is not None else None
        ),
        semantic=lambda preds: _predicates_mismatch(preds, truth),
        llm_call=llm_call,
        max_retries=max_retries,
        context_tokens=count_tokens(base_prompt),
    )


def _predicate_descriptions(schema: DomainSchema) -> str:
    """List the schema's predicates as NL task input.

    :param schema: The domain schema.
    :returns: One ``name: description`` line per predicate.
    """
    return "\n".join(
        f"  {name}: {pred.description}" for name, pred in schema.predicates.items()
    )


def _parse_lmdl_predicates(raw: str) -> Dict[str, PredicateSpec]:
    """Parse an LLM response as LMDL JSON predicate declarations.

    :param raw: The LLM's response text.
    :returns: The declared predicates, keyed by lowercased name.
    :raises ValueError: If no JSON object is found or a declaration fails
        validation.
    """
    obj = _extract_json_object(raw)
    out: Dict[str, PredicateSpec] = {}
    for name, spec in obj.items():
        if not isinstance(spec, dict):
            raise ValueError(f"predicate {name!r}: expected an object")
        try:
            out[name.lower()] = PredicateSpec.model_validate(
                {**spec, "name": name.lower()}
            )
        except ValidationError as e:
            raise ValueError(f"predicate {name!r}: {_first_pydantic_error(e)}")
    return out


def _parse_pddl_predicates(raw: str) -> Dict[str, PredicateSpec]:
    """Parse an LLM response as a PDDL ``(:predicates ...)`` block.

    :param raw: The LLM's response text; markdown fences are stripped.
    :returns: The declared predicates, keyed by lowercased name.
    :raises ValueError: If no well-formed block is found.
    """
    text = re.sub(r"```(?:pddl|lisp)?\s*", "", raw)
    return predicates_from_pddl(text)


def _typecheck_predicates(
    predicates: Dict[str, PredicateSpec], sorts: Optional[Set[str]]
) -> Optional[str]:
    """Check that all declared argument types are known sorts.

    :param predicates: The generated declarations to check.
    :param sorts: The declared sorts, or ``None`` to skip the check
        (untyped PDDL domains).
    :returns: An error message, or ``None`` when the declarations check out.
    """
    if sorts is None:
        return None
    allowed = sorts | _DEFAULT_TYPES
    for name, pred in predicates.items():
        for arg in pred.args:
            if arg.type not in allowed:
                return f"predicate {name!r}: unknown sort {arg.type!r}"
    return None


def _predicates_mismatch(
    generated: Dict[str, PredicateSpec], truth: Dict[str, PredicateSpec]
) -> Optional[str]:
    """Compare generated declarations against the reference set.

    The error names the offending predicate but never the expected arity or
    types (predicate names are already in the prompt; arities are the answer).

    :param generated: The generated declarations.
    :param truth: The reference declarations in the same format.
    :returns: A leak-safe mismatch message, or ``None`` when equivalent.
    """
    missing = sorted(set(truth) - set(generated))
    extra = sorted(set(generated) - set(truth))
    if missing:
        return f"missing predicate(s): {', '.join(missing)}"
    if extra:
        return f"unexpected predicate(s): {', '.join(extra)}"
    for name, ref in truth.items():
        gen = generated[name]
        if len(gen.args) != len(ref.args):
            return f"predicate {name!r}: wrong number of arguments"
        for g, r in zip(gen.args, ref.args):
            if not _types_compatible(g.type, r.type):
                return f"predicate {name!r}: wrong argument types"
    return None


def _generation_loop(
    base_prompt: str,
    artifact: str,
    parse: Callable,
    typecheck: Callable,
    semantic: Callable,
    llm_call: LLMCall,
    max_retries: int,
    context_tokens: int,
) -> GenerationResult:
    """Run the validate+feedback loop shared by all four evaluators.

    :param base_prompt: The full task prompt; restated on every retry.
    :param artifact: What the LLM must produce (e.g. ``"JSON object"``),
        used in the retry prompt.
    :param parse: Raw response -> parsed artifact; raises ValueError.
    :param typecheck: Parsed artifact -> error message or ``None``.
    :param semantic: Parsed artifact -> error message or ``None``.
    :param llm_call: One prompt in, one completion out; stateless.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :param context_tokens: The context size recorded on the result.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    prompt = base_prompt
    structural_valid = type_valid = semantic_valid = False
    error_msg: Optional[str] = None
    raw = ""
    output_tokens = 0

    for attempt in range(max_retries + 1):
        if attempt > 0:
            prompt = _RETRY_PROMPT.format(
                base=base_prompt, previous=raw, error=error_msg, artifact=artifact
            )

        raw = llm_call(prompt)
        output_tokens = count_tokens(raw)

        try:
            parsed = parse(raw)
        except ValueError as e:
            structural_valid = type_valid = semantic_valid = False
            error_msg = str(e)
            continue

        structural_valid = True

        error_msg = typecheck(parsed)
        if error_msg:
            type_valid = semantic_valid = False
            continue

        type_valid = True

        error_msg = semantic(parsed)
        if error_msg:
            semantic_valid = False
            continue

        semantic_valid = True
        break

    return GenerationResult(
        structural_valid=structural_valid,
        type_valid=type_valid,
        semantic_valid=semantic_valid,
        n_retries=max(0, attempt),  # type: ignore[possibly-undefined]
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        error_message=error_msg,
        raw_output=raw,
    )


def _extract_json_object(raw: str) -> dict:
    """Extract the outermost JSON object from an LLM response.

    :param raw: The LLM's response text; markdown fences are stripped.
    :returns: The decoded object.
    :raises ValueError: If no balanced, parseable JSON object is found.
    """
    text = re.sub(r"```(?:json)?\s*", "", raw).strip()
    m = re.search(r"\{", text)
    if m is None:
        raise ValueError("no JSON object found in response")
    depth = 0
    in_string = False
    escaped = False
    for i in range(m.start(), len(text)):
        c = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                obj_text = text[m.start() : i + 1]
                break
    else:
        raise ValueError("unbalanced JSON object")

    try:
        obj = json.loads(obj_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON parse error: {e}")
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def _first_pydantic_error(e: ValidationError) -> str:
    """Format a pydantic validation failure as one path-located message.

    :param e: The validation error.
    :returns: The first error as ``loc: message``.
    """
    err = e.errors()[0]
    loc = ".".join(str(p) for p in err["loc"])
    return f"{loc}: {err['msg']}" if loc else err["msg"]


class StructuredParam(BaseModel):
    """A named, typed slot in a structured-output response.

    Strict structured output forbids open-ended dicts and optional fields,
    so these response models mirror the task shapes with everything required.
    """

    name: str
    type: str


class StructuredAction(BaseModel):
    """The constrained response format for the action-generation task."""

    params: List[StructuredParam]
    pre: List[List[str]]
    add: List[List[str]]
    delete: List[List[str]]


class StructuredPredicate(BaseModel):
    """One predicate declaration in a structured-output response."""

    name: str
    args: List[StructuredParam]


class StructuredPredicates(BaseModel):
    """The constrained response format for the predicate-generation task.

    A list rather than the free-text arm's name-keyed object because strict
    JSON schemas cannot express arbitrary dict keys.
    """

    predicates: List[StructuredPredicate]


def evaluate_lmdl_structured_action(
    schema: DomainSchema,
    action_name: str,
    context: ContextResult,
    structured_call: StructuredLLMCall,
    max_retries: int = 3,
) -> GenerationResult:
    """Ask the LLM to define a held-out action under constrained decoding.

    The prompt is identical to :func:`evaluate_lmdl_action`; only the
    decoding differs (the provider enforces :class:`StructuredAction`), so
    structural validity should hold by construction and any remaining
    failures are type- or semantic-level.

    :param schema: The domain schema; supplies the ground truth, the NL
        description, and the predicate/sort universe for type checking.
    :param action_name: The held-out action to reconstruct.
    :param context: The domain context; should be
        ``lmdl_domain_context(schema, exclude_action=action_name)``.
    :param structured_call: Prompt + response format in, raw JSON text out.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    truth = schema.actions[action_name]
    base_prompt = (
        _LMDL_ACTION_TASK.format(
            context=context.text,
            name=action_name,
            description=truth.description,
        )
        + prompts.ACTION_INSTRUCTION
        + "\n"
        + prompts.ACTION_OUTPUT_FORMAT
    )
    return _generation_loop(
        base_prompt=base_prompt,
        artifact="JSON object",
        parse=lambda raw: _structured_to_action(raw, action_name),
        typecheck=lambda a: _typecheck_action(
            a, schema.predicates, sorts=set(schema.registry.sorts)
        ),
        semantic=lambda a: (
            None if _actions_equivalent(a, truth) else _ACTION_SEMANTIC_ERROR
        ),
        llm_call=lambda prompt: structured_call(prompt, StructuredAction),
        max_retries=max_retries,
        context_tokens=context.token_count,
    )


def evaluate_lmdl_structured_predicates(
    schema: DomainSchema,
    structured_call: StructuredLLMCall,
    max_retries: int = 3,
) -> GenerationResult:
    """Ask the LLM to declare the domain's predicates under constrained
    decoding.

    The prompt is identical to :func:`evaluate_lmdl_predicates`; the provider
    enforces :class:`StructuredPredicates`.

    :param schema: The domain schema; supplies the task input and the ground
        truth.
    :param structured_call: Prompt + response format in, raw JSON text out.
    :param max_retries: Extra feedback-loop attempts after an invalid output.
    :returns: The trial's validity flags, retry count, and token counts.
    """
    base_prompt = (
        _LMDL_PREDICATES_TASK.format(
            sorts=", ".join(schema.registry.sorts),
            descriptions=_predicate_descriptions(schema),
        )
        + prompts.PREDICATES_INSTRUCTION
        + "\n"
        + prompts.PREDICATES_OUTPUT_FORMAT
    )
    return _generation_loop(
        base_prompt=base_prompt,
        artifact="JSON object",
        parse=_structured_to_predicates,
        typecheck=lambda preds: _typecheck_predicates(
            preds, set(schema.registry.sorts)
        ),
        semantic=lambda preds: _predicates_mismatch(preds, schema.predicates),
        llm_call=lambda prompt: structured_call(prompt, StructuredPredicates),
        max_retries=max_retries,
        context_tokens=count_tokens(base_prompt),
    )


def _structured_to_action(raw: str, action_name: str) -> ActionSpec:
    """Convert a constrained-decoding response into an :class:`ActionSpec`.

    :param raw: The raw JSON text the provider returned.
    :param action_name: The target action name, stamped onto the result.
    :returns: The validated action.
    :raises ValueError: If the response does not validate (should not happen
        under a functioning constraint, but is still measured, not assumed).
    """
    try:
        s = StructuredAction.model_validate_json(raw)
    except ValidationError as e:
        raise ValueError(_first_pydantic_error(e))
    return ActionSpec(
        name=action_name,
        params=[p.model_dump() for p in s.params],
        pre=s.pre,
        add=s.add,
        delete=s.delete,
    )


def _structured_to_predicates(raw: str) -> Dict[str, PredicateSpec]:
    """Convert a constrained-decoding response into predicate declarations.

    :param raw: The raw JSON text the provider returned.
    :returns: The declared predicates, keyed by lowercased name (matching
        the free-text arm's shape so downstream checks are shared).
    :raises ValueError: If the response does not validate.
    """
    try:
        s = StructuredPredicates.model_validate_json(raw)
    except ValidationError as e:
        raise ValueError(_first_pydantic_error(e))
    return {
        p.name.lower(): PredicateSpec(
            name=p.name.lower(),
            args=[a.model_dump() for a in p.args],
        )
        for p in s.predicates
    }
