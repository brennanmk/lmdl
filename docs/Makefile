# Minimal makefile for the Sphinx documentation.

SPHINXBUILD ?= sphinx-build
SOURCEDIR    = .
BUILDDIR     = _build

.PHONY: html serve clean

html:
	$(SPHINXBUILD) -W -b html "$(SOURCEDIR)" "$(BUILDDIR)/html"

# Build and serve the docs locally at http://localhost:8000
serve: html
	python -m http.server --directory "$(BUILDDIR)/html"

clean:
	rm -rf "$(BUILDDIR)"
