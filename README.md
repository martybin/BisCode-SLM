# BistunCoder

BistunCoder fine-tunes a pretrained instruction-following coding model with QLoRA. The original architecture, tokenizer, and pretrained weights stay intact. Training adds a LoRA adapter on top of a 4-bit load. Nothing in this repository trains a model or a tokenizer from scratch.

The default model is `Qwen/Qwen2.5-Coder-7B-Instruct`. Changing it means editing `configs/model.yaml`. The tools do not silently swap in a smaller model.

The training configs assume one NVIDIA RTX A2000 with 12 GiB of VRAM. `bistuncoder doctor` reports the machine you actually have and leaves the model selection alone.

## Current phase

Phase 14 closes the command set. The measurements in the sections below are from this machine. The starter epoch has not been started.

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
| 14 | Tests and the command guide | `make test` |

The starter training profile is still refused at sequence length 1,024.

## Commands

From the repository root:

```bash
.venv/bin/bistuncoder doctor
.venv/bin/bistuncoder chat --adapter adapters/smoke
.venv/bin/bistuncoder serve --adapter adapters/smoke
.venv/bin/bistuncoder compare --adapter adapters/smoke
make test
```

`chat` is the interactive session. `/clear` forgets the conversation and `/exit` leaves. Repeat `--prompt` for another turn in one process. `serve` listens on `127.0.0.1:8000` and accepts the model name `bistuncoder`. A public bind address is refused.

`make test` runs the unit suite and skips the GPU load and LoRA tests. `make gpu-test` runs those two files against the configured 7B model. The unit suite does not train and does not download weights.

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
| peft | 0.22.0 |
| bitsandbytes | 0.50.2 |
| trl | 1.19.0 |
| gguf | 0.19.0 |

`peft` 0.22.0 and `bitsandbytes` 0.50.2 were installed with a dry-run that showed they would not replace torch. After installation, `torch.__version__` was still `2.15.0+cu132` and CUDA stayed available.

Unsloth 2026.12.3 requires `torch<2.15.0` and also caps Transformers and Datasets below the versions already installed. It was not installed. `trl` 1.19.0 is installed and is used by the trainer.

Do not run `pip install -r requirements.txt` on this machine. That can replace `torch 2.15.0+cu132`.

## Setup

From the repository root, with the existing virtualenv:

```bash
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/bistuncoder doctor
.venv/bin/bistuncoder model download
.venv/bin/bistuncoder model load --generate-tokens 16
.venv/bin/bistuncoder model lora --profile default
.venv/bin/bistuncoder model lora --profile attention_only
.venv/bin/bistuncoder benchmark --lora-profile default
.venv/bin/bistuncoder evaluate --base --limit 5
.venv/bin/bistuncoder train --profile smoke
.venv/bin/bistuncoder chat --adapter adapters/smoke --prompt "Write a Python function named larger that returns the greater of two numbers."
.venv/bin/bistuncoder evaluate --adapter adapters/smoke --limit 5
.venv/bin/bistuncoder compare --adapter adapters/smoke
.venv/bin/bistuncoder serve --adapter adapters/smoke
.venv/bin/bistuncoder export --format adapter --adapter adapters/smoke
.venv/bin/bistuncoder export --format merged --adapter adapters/smoke
.venv/bin/bistuncoder export --format gguf --adapter adapters/smoke
.venv/bin/bistuncoder data download --profile starter
.venv/bin/bistuncoder data prepare --profile starter
.venv/bin/bistuncoder data validate --profile starter
.venv/bin/bistuncoder data preview --profile starter --limit 3
make test
make gpu-test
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

During phase 1, `.venv/bin/python -m pytest -q` reported 26 passed and `.venv/bin/bistuncoder doctor --strict` exited 0. The current suite reports 112 passed and skips the GPU load and LoRA tests unless `BISTUNCODER_GPU_TESTS=1`. Those GPU tests passed on this machine. The smoke training run completed from `bistuncoder train --profile smoke`.

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0
- CUDA runtime 13.2, driver CUDA 13.2, NVIDIA driver 595.112.07
- VRAM: 7.53 GiB total, 7.35 GiB available
- BF16 and FP16 both measured true; trainer flags resolved to bf16 true, fp16 false
- System RAM 30.19 GiB, available 14.84 GiB, free disk 105.91 GiB
- Configured model stayed `Qwen/Qwen2.5-Coder-7B-Instruct`

This GPU reports less memory than the 12 GiB planning budget. doctor did not change the model.

## 4-bit load

`bistuncoder model download` checks the local snapshot and does not download again when `models/qwen-coder-7b` is complete. That directory is `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit` at commit `4858886f896bd05db823557fc5cbc4ac28342af7`. The configured model id remains `Qwen/Qwen2.5-Coder-7B-Instruct`.

`bistuncoder model load` loads `Qwen2ForCausalLM` with the checkpoint's NF4 config, double quantization, and bfloat16 compute. `trust_remote_code` stays false. SDPA is the attention implementation. Pretrained parameters are frozen. Qwen3.5-9B is registered as `Qwen3_5ForConditionalGeneration` plus `AutoProcessor` and is not loaded by the default command.

## Load result on this machine

Command:

```bash
.venv/bin/bistuncoder model load --json --generate-tokens 16
```

Exit code 0. Measured report:

- Architecture: `Qwen2ForCausalLM`, model type `qwen2`, attention `sdpa`
- Backend: Transformers + bitsandbytes
- Quantization: NF4, double quant, compute dtype bfloat16
- Logical parameters: 7,615,616,512. Trainable: 0. All stored weights on `cuda:0`
- Weight file: 5,547,254,632 bytes. Model footprint: 5,443,300,864 bytes
- Peak allocated VRAM during the probe: 5,600,235,008 bytes
- Forward logits shape `[1, 39, 152064]`, all finite
- Greedy 16-token continuation of "Write a Python function that reverses a string.":

```python
def reverse_string(s):
    # Initialize an empty string to store
```

The 1.5B and 3B checkpoints were not downloaded. Qwen3.5-9B weights were not downloaded. Its `config.json` was fetched only to record the architecture.

## LoRA on the 4-bit model

`bistuncoder model lora --profile default` checks the seven target modules against `Qwen2ForCausalLM`, freezes the pretrained weights, and adds one LoRA adapter. A second call is refused.

The stock PEFT helper would cast the embedding and output layer to fp32. That needs 2,180,656,128 extra bytes. After the 4-bit load, 2,194,276,352 bytes were free, and an earlier attempt to allocate the cast failed with a 2.03 GiB out-of-memory error. The base weights stay in the dtype they were loaded in. New LoRA weights are float32 and are not quantized.

| Profile | Rank | Matched modules | Trainable parameters | Percent of 7,615,616,512 | Backward |
| --- | --- | --- | --- | --- | --- |
| default | 16 | 196 | 40,370,176 | 0.530% | loss 3.979, 392 adapter tensors with gradients, 0 base tensors |
| attention_only | 8 | 112 | 5,046,272 | 0.066% | same loss, 224 adapter tensors with gradients, 0 base tensors |

The two losses match because a fresh LoRA adapter is initialized so it does not change the base model. `use_cache` is off on this training setup. Default footprint after attachment: 5,604,781,568 bytes.

## Memory sweep

`bistuncoder benchmark --lora-profile default` ran a real forward and backward pass at batch size 1. No optimizer step was taken. The model id stayed `Qwen/Qwen2.5-Coder-7B-Instruct`. `configs/training.yaml` still says `max_seq_length: 1024`; the sweep did not edit it.

Total VRAM is 8,082,096,128 bytes. A finished pass is recommended only when at least 536,870,912 bytes remain after the peak reservation.

| Length | Default LoRA, peak allocated | Default LoRA, peak reserved | Result |
| --- | --- | --- | --- |
| 512 | 6,918,059,008 | 7,243,563,008 | finished, 838,533,120 bytes left |
| 1024 | — | — | out of memory while allocating 594 MiB |
| 2048 | — | — | out of memory while allocating 1.16 GiB |
| 4096 | — | — | out of memory while allocating 296 MiB |

The recommended length on this GPU is **512**. The attention-only profile also finished at 512, with peak reserved memory of 7,063,207,936 bytes, and it also ran out of memory at 1024, 2048, and 4096. The random-token loss at 512 was 13.377. That number is only a check that the backward pass completed.

## Smoke training

`bistuncoder train --profile smoke` trained the default LoRA adapter on the original 4-bit model. Sequence length was 512, batch size 1, gradient accumulation 16, bf16 on, fp16 off, and assistant-only loss. Unsloth was not used. The base file `models/qwen-coder-7b/model.safetensors` was not modified. The adapter is in `adapters/smoke`.

The run used 100 samples that fit in 512 tokens and skipped 77 longer ones. `max_steps` is 20, which is more than one pass over those 100 samples, so the trainer continued to epoch 2.96.

| Metric | Measured |
| --- | --- |
| Optimizer updates | 20 |
| Training time | 316.7 seconds |
| Training loss | 0.185 |
| Validation loss | 0.261 |
| Samples per second | 1.011 |

The loss fell during the run. That is not a coding-quality result. The starter profile is still set to 1,024 tokens, and that length ran out of memory on this GPU, so a starter run is refused until that length is edited to 512.

`bistuncoder train --resume latest --max-steps 22` continued that same run. The checkpoint was already at step 20, so the old cap would have made no further update. With the cap raised to 22, training resumed at step 20 and finished at step 22 in 19.8 seconds. The log still contains the step 5 loss of 0.223. The best checkpoint remains step 20 because the step 22 validation loss was 0.261, slightly above 0.261 at step 20. The base weight file was not modified.

## Chat

`bistuncoder chat` loads `Qwen/Qwen2.5-Coder-7B-Instruct` in 4-bit and applies the checkpoint chat template. `--adapter` attaches one saved LoRA adapter. `--base` leaves the adapter off. Sampling uses the values in `configs/inference.yaml`: temperature 0.2, top-p 0.95, top-k 50, and repetition penalty 1.05. The system prompt is “You are BistunCoder, an expert coding assistant.” Generation stops on the tokenizer end token `<|im_end|>` or at `--max-new-tokens`. Replies are decoded from the generated token ids.

This command ran the smoke adapter for two turns, with a cap of 96 new tokens:

```bash
.venv/bin/python -m bistuncoder chat --adapter adapters/smoke \
  --prompt "Write a Python function named larger that returns the greater of two numbers." \
  --prompt "یه API ساده با FastAPI برام بنویس." \
  --max-new-tokens 96 --json
```

Exit code 0. The adapter contributed 40,370,176 LoRA parameters. The context limit read from the model was 32,768 tokens. The second turn’s prompt was 161 tokens, against 39 tokens for the first turn, so the first answer stayed in the conversation. No earlier turn was dropped. Peak allocated VRAM was 5,910,944,768 bytes. `models/qwen-coder-7b/model.safetensors` was still timestamped 2026-12-07 14:56:17.

| Turn | New tokens | Seconds | Tokens/second | Stream pieces | Stopped on end token |
| --- | --- | --- | --- | --- | --- |
| English `larger` | 96 | 2.79 | 34.45 | 71 | no, the cap was reached |
| Persian FastAPI | 96 | 2.70 | 35.60 | 39 | no, the cap was reached |

The English reply started with this function and was cut off at the cap:

```python
def larger(a, b):
    # Compare two numbers and return the larger one
    return a if a > b else b
```

The Persian reply started `با توجه به نیاز شما، یک API ساده با استفاده از FastAPI` and was also cut off at 96 tokens.

`bistuncoder chat --base` with the same sampling settings and no adapter answered “Write a Python function that reverses a string.” in 64 tokens at 45.99 tokens/second. Peak allocated VRAM was 5,588,626,432 bytes. LoRA parameter count was 0.

A separate base reply to “Reply with the single word pong and then stop.” was the text `Pong`. It used 3 tokens, including the end token, in 0.235 seconds, so `stopped_on_eos` was true. The same exchange in a terminal session, ended with `/exit`, also returned `Pong` and left the base weight file unchanged.

These replies are the text the model generated in this session.

## Base-model evaluation

`bistuncoder evaluate --base --limit 5` loaded `Qwen/Qwen2.5-Coder-7B-Instruct` with no adapter. Decoding was greedy, with 256 new tokens. Python tests ran in bubblewrap with no network, no host home directory, a 512 MiB address cap, a CPU cap, and a timeout. SQL, JavaScript, TypeScript, Go, and Laravel checks were static because those compilers are not installed. This is not a full HumanEval or MBPP score.

| Set | Measured result |
| --- | --- |
| HumanEval/0 through HumanEval/4 | 5/5 tests passed in the sandbox |
| MBPP sanitized ids 11, 12, 14, 16, 17 | 4/5 tests passed. `mbpp/14` called `find_volume` while the test expects `find_Volume` |
| Custom tasks, all 9 | 9/9 passed, including the Persian `max_value` task executed in the sandbox |
| Held-out test split, 5 spread samples | 2 Python answers had valid syntax. The other 3 were not Python, so they were not given a syntax pass or fail |
| Repetition | 0 on every set |
| Speed | 26.62 tokens/second, 4,371 new tokens in 164.2 seconds |
| Peak allocated VRAM | 5,783,183,360 bytes |

The same tasks were later run with the smoke adapter. The comparison is in the next section.

## Base versus smoke adapter

`bistuncoder evaluate --adapter adapters/smoke --limit 5` loaded the same 4-bit model, attached `adapters/smoke`, and repeated the base run. Decoding stayed greedy, with 256 new tokens. Python tests used the same bubblewrap sandbox. The adapter added 40,370,176 LoRA parameters. The base weight file was still timestamped 2026-12-07 14:56:17.

`bistuncoder compare --adapter adapters/smoke` read `outputs/evaluation/base.json` and `outputs/evaluation/smoke.json`. Scored passes stayed at **18/19**. No scored task changed, so `improved` is false and `regressed` is false. Training loss is not part of that decision.

| Set | Base | Smoke adapter |
| --- | --- | --- |
| HumanEval/0 through HumanEval/4 | 5/5 | 5/5 |
| MBPP ids 11, 12, 14, 16, 17 | 4/5 | 4/5 |
| Custom tasks, all 9 | 9/9 | 9/9 |
| Persian `max_value` | passed | passed |
| Held-out, 5 spread samples | 2 Python answers had valid syntax | 2 Python answers had valid syntax |
| Repetition | 0 | 0 |
| New tokens | 4,371 | 2,887 |
| Generation time | 164.2 seconds | 78.7 seconds |
| Speed | 26.62 tokens/second | 36.68 tokens/second |
| Peak allocated VRAM | 5,783,183,360 bytes | 5,946,277,888 bytes |

`mbpp/14` failed in both runs. The model defined `find_volume` and the test calls `find_Volume`. This is still the first five HumanEval and MBPP tasks, not a full-benchmark score.

## Local API

`bistuncoder serve --adapter adapters/smoke` loads the 4-bit model and the smoke adapter once, then listens on `127.0.0.1:8000`. `0.0.0.0` is refused because the server has no authentication. `--base` serves the original model with no adapter. Requests run one at a time on the GPU. `/health` still answers while a generation is in progress.

The OpenAI-compatible routes are `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, and `POST /v1/completions`. The model field accepts `bistuncoder` or `Qwen/Qwen2.5-Coder-7B-Instruct`. A chat completion uses the checkpoint chat template. A text completion is sent as one user turn through that same template. `stream: true` returns server-sent events. The `Authorization` header is ignored. Sampling falls back to `configs/inference.yaml` when the request omits it.

This process served the smoke adapter and answered three requests after one weight load. The base weight file was still timestamped 2026-12-07 14:56:17.

| Request | Result |
| --- | --- |
| `POST /v1/chat/completions`, temperature 0, 48 token cap, “Write a Python function named add…” | `def add(x, y): return x + y`, 17 tokens, stop, HTTP 200 in 0.617 seconds |
| `POST /v1/chat/completions` with `stream: true`, “Reply with the single word pong and then stop.” | `Pong`, 3 tokens, stop, 3 SSE events, HTTP 200 in 0.151 seconds |
| `POST /v1/completions`, temperature 0, SQL prompt | `SELECT name FROM accounts WHERE active = 1;`, 15 tokens, stop, HTTP 200 in 0.438 seconds |

An empty `messages` list returned HTTP 400. An unknown model name returned HTTP 404. `GET /health` returned HTTP 200 while the first completion was still running.

Point a local client at `http://127.0.0.1:8000/v1` with model `bistuncoder`. Continue and other OpenAI-compatible extensions can use any API key string; this server does not check it.

```json
{
  "models": [
    {
      "title": "BistunCoder",
      "provider": "openai",
      "model": "bistuncoder",
      "apiBase": "http://127.0.0.1:8000/v1",
      "apiKey": "local"
    }
  ]
}
```

## Prepared starter set

`bistuncoder data download --profile starter` found the local snapshots and did not download anything. Dataset scripts were not executed.

`bistuncoder data prepare --profile starter` used the Qwen2 tokenizer and a 1024-token limit. Samples that do not fit are dropped whole. The run kept 3000 records:

| Source | Kept | Role in the mix |
| --- | --- | --- |
| Magicoder | 1499 | `problem` to user, `solution` to assistant |
| OpenCoder | 900 | `instruction` to user, `output` to assistant |
| CommitPackFT | 600 | commit message plus old file to user, new file to assistant |
| Persian starter | 1 | the checked example in `datasets/custom/persian_coding.jsonl` |
| Company file | 0 | `datasets/custom/company_coding.jsonl` is empty |

Splits with seed 42: train 2747, validation 116, test 137. Validation passed, including the check that one group id stays in one split. Persian text is stored as Unicode, and the Python indentation in that example is unchanged.

OpenCoder rejected 46,931 rows as longer than 1024 tokens and 1,788 as benchmark overlap with the local HumanEval and MBPP files. CommitPackFT rejected 4,580 Python files that did not parse. The kept CommitPack rows are edits, and the prompt does not call every commit a bug fix. Stack Smol stayed disabled.

## Export

`bistuncoder export` reads `adapters/smoke`. The original file `models/qwen-coder-7b/model.safetensors` stayed at its 2026-12-07 14:56:17 timestamp after every export.

| Format | Output | Measured size |
| --- | --- | --- |
| Adapter | `exports/smoke/adapter/adapter_model.safetensors` | 161,533,192 bytes |
| Merged bf16 | `exports/smoke/merged`, 8 safetensors shards | 15,231,233,024 bytes |
| GGUF Q4_K_M | `exports/smoke/gguf/bistuncoder-smoke-Q4_K_M.gguf` | 4,683,016,128 bytes |

The adapter copy matches the saved LoRA file. Its SHA-256 is `d823cc9e3447c05b2a01050f0f196b3c014856a5f2dde8f1ff8bfc26416b73a3`.

The merge dequantizes each NF4 matrix on the GPU, adds that matrix’s LoRA delta, and writes bf16 shards from CPU memory. The full bf16 model was not loaded into VRAM. All 196 LoRA matrices were applied, and 143 other tensors were copied. `model.layers.0.mlp.down_proj.weight` in the first shard matched a fresh dequantization plus its LoRA delta exactly. Free disk before the merge was 105,635,508,224 bytes and available RAM was 26,371,055,616 bytes.

The GGUF file is GGUF V3, architecture `qwen2`, with 339 tensors, the Qwen chat template, and end-token id 151645. `llama-quantize` loaded the F16 conversion and wrote Q4_K_M in 43.2 seconds. The quantized model is 4,459.81 MiB, 4.91 bits per weight, reduced from 14,525.64 MiB. Ollama 0.40 rejected a direct safetensors quantize of `Qwen2ForCausalLM`. Registering the Q4 file as `bistuncoder:smoke` succeeded, and a generation request then stopped with `GGML_ASSERT(nb10 % sizeof(src1_t) == 0)`. That Ollama model was removed. The GGUF file is still on disk.

## Limits

- The Unsloth package, because installing it would replace PyTorch
- A successful generation from the Q4_K_M GGUF. Ollama stopped with a GGML assertion.
- Loading `Qwen/Qwen3.5-9B` weights
- The standard and advanced data profiles. This run used the starter cap.
- A full HumanEval or MBPP score. The base evaluation used the first five tasks.
