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

JSON Schema:

.. literalinclude:: _generated/domain-profile.schema.json
   :language: json

Problem instances (``*.problem.lmdl.json``)
-------------------------------------------

A problem instance is the direct serialization of
:class:`~lmdl.schema.ProblemSpec`: objects mapped to their sorts, plus
ground ``init`` and ``goal`` atoms (arrays of the predicate name followed by
object names):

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
