"""Chat with the original 4-bit model or a saved LoRA adapter.

Replies come from model.generate. The checkpoint's chat template is used as
shipped. This module does not invent a template or a reply.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Thread

import torch
import yaml
from transformers import TextIteratorStreamer

from bistuncoder.utils.hardware import find_project_root


class ChatError(RuntimeError):
    """Chat could not start or could not produce a reply."""


def load_inference_settings(project_root: Path, overrides: dict | None = None) -> dict:
    path = project_root / "configs" / "inference.yaml"
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    inference = loaded.get("inference") if isinstance(loaded, dict) else None
    if not isinstance(inference, dict):
        raise ChatError(f"{path} must contain an inference mapping.")
    settings = {
        "max_new_tokens": int(inference["max_new_tokens"]),
        "temperature": float(inference["temperature"]),
        "top_p": float(inference["top_p"]),
        "top_k": int(inference["top_k"]),
        "repetition_penalty": float(inference["repetition_penalty"]),
        "system_prompt": str(inference["system_prompt"]),
    }
    for key, value in (overrides or {}).items():
        if value is not None:
            settings[key] = value
    _validate_settings(settings)
    return settings


def prepare_messages(messages: list[dict], system_prompt: str) -> list[dict]:
    """Keep a client-supplied system message. Otherwise use the configured prompt."""
    prepared = [
        {"role": message.get("role"), "content": message.get("content")}
        for message in messages
    ]
    if not prepared or prepared[0].get("role") != "system":
        prepared.insert(0, {"role": "system", "content": system_prompt})
    return prepared


def settings_for_request(
    base: dict,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict:
    """Copy the session settings and apply one request's sampling overrides."""
    settings = dict(base)
    if max_new_tokens is not None:
        settings["max_new_tokens"] = int(max_new_tokens)
    if temperature is not None:
        settings["temperature"] = float(temperature)
    if top_p is not None:
        settings["top_p"] = float(top_p)
    if top_k is not None:
        settings["top_k"] = int(top_k)
    _validate_settings(settings)
    return settings


def _validate_settings(settings: dict) -> None:
    if settings["max_new_tokens"] < 1:
        raise ChatError("max_new_tokens must be at least 1.")
    if settings["temperature"] < 0:
        raise ChatError("temperature must be zero or positive.")
    if not 0 < settings["top_p"] <= 1:
        raise ChatError("top_p must be in the range (0, 1].")
    if settings["top_k"] < 1:
        raise ChatError("top_k must be at least 1.")
    if settings["repetition_penalty"] <= 0:
        raise ChatError("repetition_penalty must be positive.")
    if not str(settings["system_prompt"]).strip():
        raise ChatError("The system prompt is empty.")


def render_prompt(tokenizer, messages: list[dict]) -> str:
    if not getattr(tokenizer, "chat_template", None):
        raise ChatError("The official chat template is missing. Refusing to invent one.")
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def prompt_length(tokenizer, messages: list[dict]) -> int:
    rendered = render_prompt(tokenizer, messages)
    encoded = tokenizer(rendered, add_special_tokens=False)
    return len(encoded["input_ids"])


def fit_messages(tokenizer, messages: list[dict], max_input_tokens: int) -> tuple[list[dict], int]:
    """Drop the oldest completed turns until the prompt fits.

    The leading system message and the latest user message stay. A prompt that
    still does not fit is refused instead of being cut through the middle of
    the question.
    """
    if max_input_tokens < 1:
        raise ChatError("The context window has no room left for the prompt.")
    if not messages or messages[-1].get("role") != "user":
        raise ChatError("The conversation must end with a user message.")
    system: list[dict] = []
    rest = list(messages)
    if rest[0].get("role") == "system":
        system = [rest[0]]
        rest = rest[1:]
    dropped = 0
    while True:
        candidate = system + rest
        length = prompt_length(tokenizer, candidate)
        if length <= max_input_tokens:
            return candidate, dropped
        if len(rest) >= 3 and rest[0].get("role") == "user" and rest[1].get("role") == "assistant":
            rest = rest[2:]
            dropped += 2
            continue
        raise ChatError(
            f"The latest message is {length} tokens and the context window "
            f"allows {max_input_tokens} input tokens."
        )


def context_limit(model) -> int:
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None)
    limit = getattr(text_config, "max_position_embeddings", None) or getattr(
        config, "max_position_embeddings", None
    )
    if not limit:
        raise ChatError("The loaded model does not publish a context length.")
    return int(limit)


def eos_token_ids(tokenizer, model) -> list[int]:
    values = [getattr(tokenizer, "eos_token_id", None)]
    config = getattr(model, "config", None)
    if config is not None:
        values.append(getattr(config, "eos_token_id", None))
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            values.append(getattr(text_config, "eos_token_id", None))
    found: list[int] = []
    for value in values:
        if value is None:
            continue
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            token_id = int(item)
            if token_id not in found:
                found.append(token_id)
    if not found:
        raise ChatError("The tokenizer has no EOS id, so generation cannot stop.")
    return found


def build_generation_kwargs(settings: dict, eos_ids: list[int], pad_id: int) -> dict:
    sampling = float(settings["temperature"]) > 0
    kwargs = {
        "max_new_tokens": int(settings["max_new_tokens"]),
        "do_sample": sampling,
        "repetition_penalty": float(settings["repetition_penalty"]),
        "pad_token_id": int(pad_id),
        "eos_token_id": list(eos_ids),
        "use_cache": True,
    }
    if sampling:
        kwargs["temperature"] = float(settings["temperature"])
        kwargs["top_p"] = float(settings["top_p"])
        kwargs["top_k"] = int(settings["top_k"])
    return kwargs


def resolve_adapter_dir(project_root: Path, adapter: str) -> Path:
    path = Path(adapter)
    if not path.is_absolute():
        path = project_root / path
    return path


def assert_adapter_matches(
    adapter_dir: Path,
    *,
    model_id: str,
    snapshot_path: Path,
) -> dict:
    if not adapter_dir.is_dir():
        raise ChatError(f"No adapter directory at {adapter_dir}.")
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        raise ChatError(f"{adapter_dir} has no adapter_config.json.")
    weights = adapter_dir / "adapter_model.safetensors"
    if not weights.is_file():
        raise ChatError(
            f"{adapter_dir} has no adapter_model.safetensors. "
            "Refusing to load another weight format."
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ChatError(f"Unsupported adapter type {config.get('peft_type')!r}. Expected LORA.")
    meta_path = adapter_dir / "training_meta.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        trained_on = meta.get("model_id")
        if trained_on and trained_on != model_id:
            raise ChatError(
                f"This adapter was trained on {trained_on}, not {model_id}. "
                "The configured model was not changed."
            )
    base = config.get("base_model_name_or_path")
    if base:
        candidate = Path(str(base))
        if candidate.exists() and candidate.resolve() != snapshot_path.resolve():
            raise ChatError(
                "The adapter points at a different base snapshot "
                f"({candidate}) than the model being loaded ({snapshot_path})."
            )
    return {"config": config, "meta": meta, "weight_bytes": weights.stat().st_size}


def _enable_cache(model) -> None:
    seen: list[object] = []
    current = model
    for _ in range(4):
        if current is None or current in seen:
            break
        seen.append(current)
        config = getattr(current, "config", None)
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = True
        generation = getattr(current, "generation_config", None)
        if generation is not None and hasattr(generation, "max_length"):
            generation.max_length = None
        current = getattr(current, "base_model", None) or getattr(current, "model", None)


def _lora_parameter_count(model) -> int:
    return sum(int(parameter.numel()) for name, parameter in model.named_parameters() if "lora_" in name)


def generate_reply(model, tokenizer, prompt: str, settings: dict, on_token=None) -> dict:
    if not prompt.strip():
        raise ChatError("The rendered prompt is empty.")
    eos_ids = eos_token_ids(tokenizer, model)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_ids[0]
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    prompt_length = int(encoded["input_ids"].shape[-1])
    kwargs = build_generation_kwargs(settings, eos_ids, int(pad_id))
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    kwargs["streamer"] = streamer
    holder: dict = {}

    def _run() -> None:
        try:
            with torch.inference_mode():
                holder["sequences"] = model.generate(**encoded, **kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            holder["error"] = ChatError(f"CUDA out of memory during generation: {exc}")
        except Exception as exc:
            holder["error"] = exc
        finally:
            try:
                streamer.on_finalized_text("", stream_end=True)
            except Exception:
                streamer.text_queue.put(streamer.stop_signal)

    worker = Thread(target=_run, daemon=True)
    started = time.perf_counter()
    worker.start()
    chunks: list[str] = []
    try:
        for piece in streamer:
            if piece:
                chunks.append(piece)
                if on_token is not None:
                    on_token(piece)
    finally:
        worker.join()
    elapsed = time.perf_counter() - started
    if holder.get("error") is not None:
        raise holder["error"]
    sequences = holder.get("sequences")
    if sequences is None:
        raise ChatError("Generation finished without token ids.")
    new_ids = sequences[0, prompt_length:]
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    count = int(new_ids.shape[-1])
    last = int(new_ids[-1].item()) if count else None
    return {
        "text": text,
        "new_tokens": count,
        "seconds": elapsed,
        "tokens_per_second": None if elapsed == 0 else count / elapsed,
        "stream_chunks": len(chunks),
        "stopped_on_eos": last in eos_ids if last is not None else False,
        "input_tokens": prompt_length,
    }


class ChatSession:
    """One loaded model and its conversation."""

    def __init__(self, project_root: Path, *, adapter: str | None, base: bool, settings: dict):
        if base and adapter:
            raise ChatError("Pass either --base or --adapter, not both.")
        if not base and not adapter:
            raise ChatError("Pass --adapter or --base. Nothing was launched.")
        from bistuncoder.models.loader import load_pretrained_model

        self.root = project_root
        self.settings = settings
        self.adapter_dir: Path | None = None
        if adapter:
            self.adapter_dir = resolve_adapter_dir(project_root, adapter)
            if not self.adapter_dir.is_dir():
                smoke = project_root / "adapters" / "smoke" / "adapter_config.json"
                hint = f" The smoke adapter is at {smoke.parent}." if smoke.is_file() else ""
                raise ChatError(f"No adapter directory at {self.adapter_dir}.{hint}")
        self._loaded = load_pretrained_model(project_root, generate_tokens=0)
        self.model = self._loaded["model"]
        self.tokenizer = self._loaded["tokenizer"]
        self.model_id = self._loaded["report"]["model_id"]
        self.snapshot_path = Path(self._loaded["report"]["path"])
        weight = self.snapshot_path / "model.safetensors"
        self.base_mtime = weight.stat().st_mtime if weight.is_file() else None
        self.adapter_report: dict | None = None
        if adapter:
            self.adapter_report = assert_adapter_matches(
                self.adapter_dir,
                model_id=self.model_id,
                snapshot_path=self.snapshot_path,
            )
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir, is_trainable=False)
            if _lora_parameter_count(self.model) <= 0:
                raise ChatError(f"{self.adapter_dir} loaded no LoRA parameters.")
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        _enable_cache(self.model)
        self.context_limit = context_limit(self.model)
        self.messages: list[dict] = [
            {"role": "system", "content": str(settings["system_prompt"])}
        ]
        self.turns: list[dict] = []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def complete(self, messages: list[dict], settings: dict | None = None, on_token=None) -> dict:
        """Generate one reply for this message list. The chat history is left unchanged."""
        active = self.settings if settings is None else settings
        prepared = prepare_messages(messages, str(active["system_prompt"]))
        if prepared[-1].get("role") != "user":
            raise ChatError("The conversation must end with a user message.")
        budget = self.context_limit - int(active["max_new_tokens"])
        fitted, dropped = fit_messages(self.tokenizer, prepared, budget)
        prompt = render_prompt(self.tokenizer, fitted)
        reply = generate_reply(self.model, self.tokenizer, prompt, active, on_token=on_token)
        reply["dropped_messages"] = dropped
        return reply

    def ask(self, user_text: str, on_token=None) -> dict:
        text = user_text.strip()
        if not text:
            raise ChatError("The user message is empty.")
        self.messages.append({"role": "user", "content": user_text})
        budget = self.context_limit - int(self.settings["max_new_tokens"])
        fitted, dropped = fit_messages(self.tokenizer, self.messages, budget)
        prompt = render_prompt(self.tokenizer, fitted)
        reply = generate_reply(self.model, self.tokenizer, prompt, self.settings, on_token=on_token)
        self.messages.append({"role": "assistant", "content": reply["text"]})
        if dropped:
            # Keep the system prompt and the turns that were actually shown to the model.
            self.messages = fitted + [{"role": "assistant", "content": reply["text"]}]
        turn = {
            "prompt": user_text,
            "dropped_messages": dropped,
            **reply,
        }
        self.turns.append(turn)
        return turn

    def report(self) -> dict:
        weight = self.snapshot_path / "model.safetensors"
        mtime = weight.stat().st_mtime if weight.is_file() else None
        unchanged = self.base_mtime is not None and mtime == self.base_mtime
        payload = {
            "model_id": self.model_id,
            "adapter": None if self.adapter_dir is None else str(self.adapter_dir),
            "base_only": self.adapter_dir is None,
            "system_prompt": self.settings["system_prompt"],
            "max_new_tokens": self.settings["max_new_tokens"],
            "temperature": self.settings["temperature"],
            "top_p": self.settings["top_p"],
            "top_k": self.settings["top_k"],
            "repetition_penalty": self.settings["repetition_penalty"],
            "context_limit": self.context_limit,
            "lora_parameters": 0 if self.adapter_dir is None else _lora_parameter_count(self.model),
            "turns": self.turns,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
            "base_weights_unchanged": unchanged,
            "base_weight_mtime": self.base_mtime,
        }
        output = self.root / "outputs" / "chat" / "last.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        payload["output_path"] = str(output)
        return payload

    def close(self) -> None:
        model = getattr(self, "model", None)
        loaded = getattr(self, "_loaded", None)
        self.model = None
        self._loaded = None
        del model
        del loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_prompts(session: ChatSession, prompts: list[str], on_token=None, before_turn=None) -> dict:
    try:
        for prompt in prompts:
            if before_turn is not None:
                before_turn(prompt)
            session.ask(prompt, on_token=on_token)
        report = session.report()
    finally:
        session.close()
    if not report["base_weights_unchanged"]:
        raise ChatError("The base model weight file changed during chat. That must not happen.")
    return report
