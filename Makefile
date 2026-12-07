PYTHON ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: install doctor test

install:
	$(PYTHON) -m pip install -e . --no-deps

doctor:
	$(PYTHON) -m bistuncoder doctor

test:
	$(PYTHON) -m pytest -q
