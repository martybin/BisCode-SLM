PYTHON ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: install doctor test gpu-test

install:
	$(PYTHON) -m pip install -e . --no-deps

doctor:
	$(PYTHON) -m bistuncoder doctor

test:
	$(PYTHON) -m pytest -q

gpu-test:
	BISTUNCODER_GPU_TESTS=1 $(PYTHON) -m pytest -q tests/test_model_load_gpu.py tests/test_lora_gpu.py
