"""
Reusable prompt snippets for putting LMDL in front of an LLM.

These are composable building blocks, not full prompts, in three roles:

- a *legend* explaining the rendered domain notation (pair it with
  :func:`~lmdl.nl.domain_nl`);
- *task instructions* saying what to do;
- *output formats* describing the acceptable JSON, each matching what the
  corresponding pydantic model validates, so a compliant response
  deserializes directly.

A typical composition supplies context, then an instruction, then a format::

    prompt = (
        prompts.DOMAIN_LEGEND
        + domain_nl(schema)
        + "\\n\\nProblem:\\n" + problem_nl(problem, schema)
        + "\\n" + prompts.PLAN_INSTRUCTION
        + "\\n" + prompts.PLAN_OUTPUT_FORMAT
    )

The experiment harness builds its prompts from these same snippets.
"""

DOMAIN_LEGEND = """\
The planning domain below is given as typed predicates and actions. Each
predicate is listed as name(arg: sort) followed by its meaning; ground atoms
of these predicates make up the world state. Each action lists its typed
parameters and meaning, then its preconditions (atoms that must all hold for
the action to apply) and its effects (atoms added to and deleted from the
state when it does).

"""
"""Explains the notation :func:`~lmdl.nl.domain_nl` renders, for models
that have never seen it. Prepend it to the rendered domain text."""


PLAN_INSTRUCTION = """\
Find a plan: a sequence of actions that transforms the initial state into
one satisfying the goal.
"""
"""The plan-generation task instruction."""

PLAN_OUTPUT_FORMAT = """\
Respond with ONLY a JSON array, no markdown, no commentary. Each step must be:
  {"action": "<action_name>", "params": {"<param_name>": "<object_name>", ...}}
"""
"""The acceptable response shape for a plan: a JSON action sequence, one
object per step, binding each action parameter to an object name."""


ACTION_INSTRUCTION = """\
Define this action: its typed parameters, its preconditions, and its
add/delete effects.
"""
"""The action-generation task instruction; the surrounding prompt must say
which action (name and description)."""

ACTION_OUTPUT_FORMAT = """\
Respond with ONLY a JSON object with exactly these keys, no markdown, no
commentary:
  {"params": [{"name": "<param>", "type": "<sort>"}, ...],
   "pre":    [["<predicate>", "<param>", ...], ...],
   "add":    [["<predicate>", "<param>", ...], ...],
   "delete": [["<predicate>", "<param>", ...], ...]}

Each atom is an array: the predicate name followed by parameter names.
"pre" lists the preconditions, "add"/"delete" the effects.
"""
"""The acceptable response shape for one action definition: the canonical
:class:`~lmdl.schema.ActionSpec` JSON minus the name, which the caller
already knows."""


PREDICATES_INSTRUCTION = """\
Declare each predicate listed above with its typed argument list.
"""
"""The predicate-generation task instruction; the surrounding prompt must
list the predicates (names and descriptions)."""

PREDICATES_OUTPUT_FORMAT = """\
Respond with ONLY a JSON object mapping each predicate name to its argument
list, no markdown, no commentary:
  {"<name>": {"args": [{"name": "<arg>", "type": "<sort>"}, ...]}, ...}

A predicate with no arguments has "args": [].
"""
"""The acceptable response shape for predicate declarations: the domain
profile's name-keyed JSON (see the JSON formats documentation)."""
