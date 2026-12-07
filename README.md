# BistunCoder

BistunCoder fine-tunes a pretrained instruction-following coding model with QLoRA. The original architecture, tokenizer, and pretrained weights stay intact. Training adds a LoRA adapter on top of a 4-bit load. Nothing in this repository trains a model or a tokenizer from scratch.

The default model is `Qwen/Qwen2.5-Coder-7B-Instruct`. Changing it means editing `configs/model.yaml`. The tools do not silently swap in a smaller model.

The training configs assume one NVIDIA RTX A2000 with 12 GiB of VRAM. `bistuncoder doctor` reports the machine you actually have and leaves the model selection alone.

## Current phase

Phase 1 is in place: project layout, configuration, dependency pins, and hardware diagnostics.

| Phase | What it adds | Command |
| --- | --- | --- |
| 1 | Diagnostics and project layout | `bistuncoder doctor` |
| 2 | Pretrained 4-bit loading | `bistuncoder model download` |
| 3 | Dataset download and preparation | `bistuncoder data download` |
| 4 | LoRA module check | covered by phase 2–7 tests |
| 5 | VRAM benchmark | `bistuncoder benchmark` |
| 6 | Base-model evaluation | `bistuncoder evaluate --base` |
| 7 | QLoRA training | `bistuncoder train --profile smoke` |
| 8 | Smoke training run | same train command, executed |
| 9 | Checkpoint resume | `bistuncoder train --resume latest` |
| 10 | Chat | `bistuncoder chat` |
| 11 | Base vs adapter comparison | `bistuncoder compare` |
| 12 | Local API | `bistuncoder serve` |
| 13 | Export | `bistuncoder export` |
| 14 | Remaining tests and docs | — |

Commands from later phases parse, then exit with a message. They do not download, train, or serve.

## Environment that was verified

These packages were already installed together. doctor reads them and does not upgrade them.

| Package | Version |
| --- | --- |
| Python | 3.14.4 |
| torch | 2.15.0+cu132 |
| transformers | 5.22.2 |
| datasets | 5.2.0 |
| accelerate | 1.15.0 |
| safetensors | 0.8.0 |
| huggingface_hub | 2.6.0 |
| tokenizers | 0.23.3 |
| numpy | 2.5.4 |
| pydantic | 2.14.3 |
| PyYAML | 6.0.3 |
| rich | 15.0.0 |
| fastapi | 0.162.5 |
| uvicorn | 0.54.0 |
| tensorboard | 2.21.0 |
| pytest | 9.2.0 |

An earlier check in this session reported `huggingface_hub` 2.4.0. By the time `bistuncoder doctor` ran, the same virtualenv reported 2.6.0. PyTorch stayed `2.15.0+cu132` with CUDA available, so the pin matches 2.6.0. doctor does not downgrade it.

`peft`, `trl`, `bitsandbytes`, and `unsloth` are not installed. They stay out of the pin list until a later phase checks that installing them leaves this CUDA build of PyTorch in place.

Do not run `pip install -r requirements.txt` on this machine. That can replace `torch 2.15.0+cu132`.

## Setup

From the repository root, with the existing virtualenv:

```bash
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/bistuncoder doctor
.venv/bin/python -m pytest -q
```

`make doctor` and `make test` call the same commands. `make install` is the editable install with `--no-deps`.

Copy `.env.example` to `.env` if you want a local Hugging Face cache under `models/hub`. Weights, adapters, checkpoints, and processed datasets are gitignored.

## Layout

```text
configs/                 model, data, QLoRA, training, evaluation, inference
src/bistuncoder/         package
datasets/custom/         local JSONL (one Persian starter example)
datasets/raw/            downloads, gitignored
datasets/processed/      prepared splits, gitignored
models/ adapters/ checkpoints/ outputs/ logs/
tests/
```

`datasets/custom/persian_coding.jsonl` contains one starter example from the project brief. It is not a verified corpus. `datasets/custom/company_coding.jsonl` is empty. The Stack Smol dataset is disabled in `configs/datasets.yaml` and is not mixed into supervised chat data.

## doctor

`bistuncoder doctor` prints the GPU, CUDA runtime, compute capability, VRAM, BF16/FP16, system RAM, free disk, resolved training precision, and package versions. `--json` prints the same report. `--strict` exits 1 when CUDA is missing, a core package is missing, silent model fallback is enabled, or remote model code is trusted.

`configs/training.yaml` sets `bf16: auto` and `fp16: auto`. doctor resolves that to one dtype. It never enables BF16 and FP16 together.

## Doctor result on this machine

`.venv/bin/python -m pytest -q` reported 26 passed. `.venv/bin/bistuncoder doctor --strict` then exited 0.

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0
- CUDA runtime 13.2, driver CUDA 13.2, NVIDIA driver 595.112.07
- VRAM: 7.53 GiB total, 7.35 GiB available
- BF16 and FP16 both measured true; trainer flags resolved to bf16 true, fp16 false
- System RAM 30.19 GiB, available 14.84 GiB, free disk 105.91 GiB
- Configured model stayed `Qwen/Qwen2.5-Coder-7B-Instruct`

This GPU reports less memory than the 12 GiB planning budget. doctor did not change the model.

## What is not tested yet

Phase 1 does not load a model. These parts are still untested because their code is not written:

- 4-bit NF4 loading and Unsloth
- LoRA target modules on a real Qwen architecture
- dataset download and cleaning
- a forward/backward VRAM sweep
- training, checkpoints, chat, the API, and export

The live doctor test does run on the GPU that is installed in this machine. It checks that CUDA is visible and that the resolved precision flags are not both true. It does not allocate a model.
