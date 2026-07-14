CLI tools
==================

Installing the package registers one console script, ``lmdl-convert``
(equivalently ``python -m lmdl.convert``).

lmdl-convert
------------

Converts a file to the opposite representation, detecting the input kind
from its content rather than its filename:

.. code-block:: text

   lmdl-convert [-h] [-o OUTPUT] [--name NAME] input

============================================  =========================
input content                                 output
============================================  =========================
PDDL domain ``(define (domain ...))``         LMDL domain JSON
PDDL problem ``(define (problem ...))``       LMDL problem JSON
LMDL domain JSON (sorts/predicates/actions)   PDDL domain
LMDL problem JSON (objects/init/goal)         PDDL problem
============================================  =========================

Options:

``-o, --output PATH``
    Write the result to a file instead of stdout.

``--name NAME``
    The domain name written into compiled PDDL headers (LMDL JSON carries no
    domain name). Default: ``domain``. Ignored for other conversions.

Unrecognizable input exits non-zero with a one-line reason, so the tool
composes in shell pipelines.

Bootstrapping a domain profile
------------------------------

Converting benchmark PDDL is the quickest way to start a new LMDL domain:
the planning structure comes across mechanically, then you author the NL
fields PDDL cannot express:

.. code-block:: bash

   lmdl-convert blocksworld.pddl -o blocksworld.lmdl.json
   # then fill in each predicate's "description" and "template",
   # and each action's "description" (see the JSON formats page)

PDDL -> LMDL is lossy upward in exactly this sense: ``description`` and
``template`` come out empty. LMDL -> PDDL is the standard compilation path
and preserves the planning structure exactly (see the round-trip example).

The same conversions are available in Python via
:func:`~lmdl.pddl.domain_from_pddl`, :func:`~lmdl.pddl.problem_from_pddl`,
:func:`~lmdl.pddl.build_domain`, and
:func:`~lmdl.pddl.build_problem_from_spec`.
