Examples
========

Load LMDL files and compile them to PDDL
----------------------------------------

The ``*.lmdl.json`` files serve as the single source of truth; in an ideal
use case PDDL is generated from LMDL and never authored by hand. Both file
kinds compile. (The reverse direction --- ingesting existing PDDL into LMDL
--- also exists; see :doc:`cli`.)

.. code-block:: python

   from pathlib import Path
   from lmdl import (
       build_domain,
       build_problem_from_spec,
       load_domain_schema,
       load_problem_spec,
   )

   schema = load_domain_schema(Path("blocksworld.lmdl.json"))
   problem = load_problem_spec(Path("bw3.problem.lmdl.json"))

   print(build_domain(schema, "blocksworld"))
   print(build_problem_from_spec(problem))

.. code-block:: lisp

   (define (domain blocksworld)
     (:requirements :strips :typing)
     (:types block)
     (:predicates
       (clear ?x - block)
       ...
     (:action stack
       :parameters (?ob - block ?underob - block)
       :precondition (and (clear ?underob) (holding ?ob))
       :effect (and (handempty) (clear ?ob) (on ?ob ?underob)
                    (not (clear ?underob)) (not (holding ?ob)))))

   (define (problem bw3)
     (:domain blocksworld)
     (:objects a - block b - block)
     (:init
       (clear a)
       (clear b)
       (handempty)
       (ontable a)
       (ontable b)
     )
     (:goal (and (on a b)))
   )

Render LMDL as natural language
-------------------------------

Domains and problems both render to NL --- the domain from its authored
``description`` fields, the problem by template substitution over its ground
atoms --- no LLM in the loop:

.. code-block:: python

   from lmdl import domain_nl, problem_nl

   print(domain_nl(schema))
   print(problem_nl(problem, schema))

.. code-block:: text

   Predicates:
     clear(x: block) — Block x has nothing on top of it.
     ontable(x: block) — Block x is resting directly on the table.
     ...

   Actions:
     stack(ob: block, underob: block) — Stack a held block on top of another clear block.
       preconditions: clear(underob), holding(ob)
       add: handempty, clear(ob), on(ob, underob)
       delete: clear(underob), holding(ob)
     ...

.. code-block:: text

   Objects:
     block: a, b

   Initial state:
     - block a has nothing on top of it
     - block b has nothing on top of it
     - the hand is empty
     - block a is on the table
     - block b is on the table

   Goal:
     - block a is on top of block b

Author a domain and a problem in Python
---------------------------------------

Domains and problems can be built programmatically and persisted to their
canonical JSON forms:

.. code-block:: python

   from lmdl import (
       ActionParam,
       ActionSpec,
       DomainSchema,
       PredicateArg,
       PredicateSpec,
       PrimitiveRegistry,
       save_domain_schema,
   )

   schema = DomainSchema(registry=PrimitiveRegistry(sorts=["box"]))
   schema.add_predicate(
       PredicateSpec(
           name="open",
           args=[PredicateArg(name="b", type="box")],
           description="Box b is open.",
           template="box {b} is open",
       )
   )
   schema.add_action(
       ActionSpec(
           name="open-box",
           params=[ActionParam(name="b", type="box")],
           description="Open a closed box.",
           pre=[["closed", "b"]],
           add=[["open", "b"]],
           delete=[["closed", "b"]],
       )
   )
   save_domain_schema(schema, Path("mydomain.lmdl.json"))

A problem instance for that domain is just objects, ground init atoms, and
a goal:

.. code-block:: python

   from lmdl import ProblemSpec, save_problem_spec

   problem = ProblemSpec(
       name="two-boxes",
       domain="shoebox",
       objects={"a": "box", "b": "box"},
       init=[["closed", "a"], ["open", "b"]],
       goal=[["open", "a"]],
   )
   save_problem_spec(problem, Path("two-boxes.problem.lmdl.json"))

Use PDDL extensions
-------------------

Actions and domains accept the optional extension fields directly; they
compile to the matching PDDL requirement and default empty otherwise (see
:doc:`formats`). A numeric, costed action with a negative precondition:

.. code-block:: python

   from lmdl import (
       ActionParam, ActionSpec, DomainSchema, FunctionSpec, NumericCondition,
       NumericEffect, PredicateArg, PrimitiveRegistry, build_domain,
   )

   schema = DomainSchema(
       registry=PrimitiveRegistry(sorts=["truck"]),
       functions={"fuel": FunctionSpec(name="fuel",
                                       args=[PredicateArg(name="t", type="truck")])},
   )
   schema.add_action(
       ActionSpec(
           name="drive",
           params=[ActionParam(name="t", type="truck")],
           neg_pre=[["broken", "t"]],                                # not broken
           num_pre=[NumericCondition(op=">=", lhs=["fuel", "t"], rhs=10)],
           num_effects=[NumericEffect(op="decrease", lhs=["fuel", "t"], rhs=10)],
           add=[["moved", "t"]],
           cost=3,
       )
   )
   print(build_domain(schema))   # emits :numeric-fluents, :negative-preconditions, :action-costs

The numeric forward simulator that validates plans over such a domain lives
in the experiment harness (``experiments/harness/numeric.py``); base LMDL is
representation and compilation only.

Build an LLM prompt
-------------------

:mod:`lmdl.prompts` ships composable snippets in three roles: a *legend*
explaining the rendered domain notation, *task instructions* saying what to
do, and *output formats* describing the acceptable JSON (each matching what
the pydantic models validate). A complete planning prompt is context, then
instruction, then format:

.. code-block:: python

   from lmdl import domain_nl, problem_nl, prompts

   prompt = (
       prompts.DOMAIN_LEGEND
       + domain_nl(schema)
       + "\n\nProblem:\n" + problem_nl(problem, schema)
       + "\n" + prompts.PLAN_INSTRUCTION
       + "\n" + prompts.PLAN_OUTPUT_FORMAT
   )

The model's JSON response then validates directly against the pydantic
models (next section).

Validate LLM output
-------------------

The canonical form is pydantic, so deserialization *is* validation --- a
malformed response fails immediately with a path-located error suitable for
a correction loop, and structured-output APIs can enforce the format at
generation time:

.. code-block:: python

   from pydantic import ValidationError
   from lmdl import ActionSpec

   llm_output = '{"name": "stack", "params": [{"name": "ob", "type": "block"}], '
   llm_output += '"pre": [["holding", "ob"]], "add": "oops", "delete": []}'

   try:
       action = ActionSpec.model_validate_json(llm_output)
   except ValidationError as e:
       print(e.errors()[0]["loc"], e.errors()[0]["msg"])
       # ('add',) Input should be a valid array

Convert files from the command line
-----------------------------------

``lmdl-convert`` detects the input kind from its content and converts to the
opposite representation:

.. code-block:: bash

   lmdl-convert domain.pddl -o domain.lmdl.json        # PDDL domain  -> LMDL JSON
   lmdl-convert instance-0.pddl                        # PDDL problem -> LMDL JSON (stdout)
   lmdl-convert domain.lmdl.json --name blocksworld    # LMDL domain  -> PDDL
   lmdl-convert p.problem.lmdl.json                    # LMDL problem -> PDDL

See :doc:`cli` for the full reference and the profile-bootstrapping
workflow.

Round-trip a problem instance
-----------------------------

:class:`~lmdl.schema.ProblemSpec` is the canonical form; PDDL compiles from
it and parses back to it losslessly:

.. code-block:: python

   from lmdl import ProblemSpec, build_problem_from_spec, problem_from_pddl

   spec = ProblemSpec(
       name="bw3",
       domain="blocksworld",
       objects={"a": "block", "b": "block"},
       init=[["ontable", "a"], ["ontable", "b"], ["clear", "a"],
             ["clear", "b"], ["handempty"]],
       goal=[["on", "a", "b"]],
   )
   pddl = build_problem_from_spec(spec)
   assert problem_from_pddl(pddl).init_atoms() == spec.init_atoms()
