JSON formats
================

LMDL has two file kinds, both plain JSON validated by pydantic on load. The
JSON Schemas below are generated at documentation build time from the live
pydantic models (:func:`~lmdl.schema.domain_profile_json_schema` and
``ProblemSpec.model_json_schema()``), so they cannot drift from the code.

Both formats tolerate unknown fields on load: richer LMDL dialects extend
the schema with their own fields, and base LMDL ignores them. The schemas
therefore describe what base LMDL reads and writes, not an exhaustive
whitelist.

Domain profiles (``*.lmdl.json``)
---------------------------------

A domain profile carries the sorts, predicates, and actions. Predicates and
actions are *name-keyed*: the name is the JSON key, not a field of the
value. A complete minimal profile:

.. code-block:: json

   {
     "sorts": ["box"],
     "predicates": {
       "open": {
         "args": [{"name": "b", "type": "box"}],
         "description": "Box b is open.",
         "template": "box {b} is open"
       },
       "closed": {
         "args": [{"name": "b", "type": "box"}],
         "description": "Box b is closed.",
         "template": "box {b} is closed"
       }
     },
     "actions": {
       "open-box": {
         "params": [{"name": "b", "type": "box"}],
         "description": "Open a closed box.",
         "pre": [["closed", "b"]],
         "add": [["open", "b"]],
         "delete": [["closed", "b"]]
       }
     }
   }

Atoms (``pre`` / ``add`` / ``delete`` entries) are arrays of the predicate
name followed by parameter names. Each predicate's ``description`` is NL for
prompts, and its ``template`` renders ground atoms of that predicate as
sentences by ``{arg}`` substitution.

PDDL feature extensions
~~~~~~~~~~~~~~~~~~~~~~~~~

Beyond STRIPS, a profile may use common PDDL requirements. Every extension
field is optional and defaults empty, so pure-STRIPS profiles are unchanged;
each compiles to the matching PDDL construct via :func:`~lmdl.pddl.build_domain`
and parses back via :func:`~lmdl.pddl.domain_from_pddl`.

- **Type hierarchy** (``:typing``) --- a top-level ``supertypes`` map records
  ``subtype: supertype`` edges; a slot typed with a supertype accepts objects
  of any subtype. Compiles to ``truck airplane - vehicle`` in ``(:types ...)``.

  .. code-block:: json

     {"sorts": ["vehicle", "truck", "airplane", "location"],
      "supertypes": {"truck": "vehicle", "airplane": "vehicle"}}

- **Action costs** (``:action-costs``) --- an action's ``cost`` compiles to
  ``(increase (total-cost) n)`` with a ``(:functions (total-cost))`` block.
- **Negative preconditions** (``:negative-preconditions``) --- an action's
  ``neg_pre`` lists atoms that must *not* hold; compiles to ``(not ...)``.
- **Conditional effects** (``:conditional-effects``) --- ``cond_effects`` is a
  list of ``{"when": [...], "add": [...], "delete": [...]}`` objects, each
  applied only when its ``when`` atoms hold; compiles to ``(when ...)``.
- **Numeric fluents** (``:numeric-fluents``) --- a top-level ``functions`` map
  declares numeric state variables (like ``predicates`` but numeric-valued);
  an action's ``num_pre`` holds comparisons and ``num_effects`` holds
  ``assign``/``increase``/``decrease`` updates. A problem's ``init_num`` gives
  the initial values.

  .. code-block:: json

     {"functions": {"fuel": {"args": [{"name": "t", "type": "truck"}]}},
      "actions": {"drive": {
        "params": [{"name": "t", "type": "truck"}],
        "pre": [], "add": [["moved", "t"]], "delete": [],
        "num_pre": [{"op": ">=", "lhs": ["fuel", "t"], "rhs": 10}],
        "num_effects": [{"op": "decrease", "lhs": ["fuel", "t"], "rhs": 10}]}}}

The JSON Schema below --- generated from the live models --- carries all of
these fields.

JSON Schema:

.. literalinclude:: _generated/domain-profile.schema.json
   :language: json

Problem instances (``*.problem.lmdl.json``)
-------------------------------------------

A problem instance is the direct serialization of
:class:`~lmdl.schema.ProblemSpec`: objects mapped to their sorts, plus
ground ``init`` and ``goal`` atoms (arrays of the predicate name followed by
object names). Numeric domains additionally carry ``init_num`` --- a list of
``{"func": ["fuel", "truck1"], "value": 50}`` entries giving the initial value
of each ground function term:

.. code-block:: json

   {
     "name": "two-boxes",
     "domain": "shoebox",
     "objects": {"a": "box", "b": "box"},
     "init": [["closed", "a"], ["open", "b"]],
     "goal": [["open", "a"]]
   }

JSON Schema:

.. literalinclude:: _generated/problem.schema.json
   :language: json
