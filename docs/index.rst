LMDL --- Language-Model Domain Language
=======================================

A meta-language for the LLM/symbolic-planner interface. LMDL lets you
define a planning domain as typed, pydantic-validated JSON that LLMs
can generate reliably, with PDDL as a compilation target and
template-driven natural-language rendering. Natural language
descriptions can also be added to objects and actions, making it
easier for an LLM to reason over them.

Alongside STRIPS, LMDL covers the common PDDL requirements --- type
hierarchies, action costs, negative preconditions, conditional effects,
and numeric fluents --- each an optional, default-empty field that
compiles to and parses back from its PDDL construct (see :doc:`formats`).

Installation
------------

Install the latest release from `PyPI <https://pypi.org/project/lmdl/>`_:

.. code-block:: bash

   pip install lmdl

This installs the ``lmdl`` package and the ``lmdl-convert`` command-line
tool. LMDL requires Python 3.12 or newer.

To install from source for development, see the ``Dev setup`` section of the
project `README <https://github.com/brennanmk/lmdl#dev-setup>`_.

.. toctree::
   :maxdepth: 2

   examples
   formats
   cli
   api
