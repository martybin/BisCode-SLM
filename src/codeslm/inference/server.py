"""Local chat page and an OpenAI-compatible endpoint for the trained checkpoint.

The model completes a code prefix. A natural-language request is placed in a
comment so the base model is at least looking at source text. This is not an
instruction-following assistant and it does not edit a project unless the user
saves a file from the page.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from dataclasses import dataclass
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from codeslm.inference.errors import InferenceError
from codeslm.inference.generate import generate, load_model
from codeslm.tokenizer.bpe import CodeTokenizer

MODEL_NAME = "codeslm-168m"
_CODE_PREFIXES = ("def ", "class ", "for ", "while ", "if ", "import ", "from ", "async ", "#")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[ChatMessage]
    max_tokens: int = 160
    temperature: float = 0.8
    top_p: float = 0.95
    repetition_penalty: float = 1.15


class SaveRequest(BaseModel):
    project: str
    path: str = Field(description="File path relative to the project directory.")
    content: str


@dataclass
class Engine:
    model: torch.nn.Module
    tokenizer: CodeTokenizer
    device: torch.device


def completion_prefix(text: str) -> str:
    """Turn a chat message into a code prefix the base model can continue."""
    cleaned = text.strip()
    if not cleaned:
        raise InferenceError("prompt is empty")
    if cleaned.startswith(_CODE_PREFIXES):
        return cleaned if cleaned.endswith("\n") else cleaned + "\n"
    comment = " ".join(cleaned.split())
    return f"# {comment}\ndef "


def safe_destination(project: str, relative_path: str) -> Path:
    """Resolve a file inside a project and reject paths that leave it."""
    root = Path(project).expanduser().resolve()
    if not root.is_dir():
        raise InferenceError(f"project directory does not exist: {root}")
    if not relative_path or relative_path.strip() == "":
        raise InferenceError("file path is empty")
    candidate = (root / relative_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise InferenceError("file path leaves the project directory")
    if candidate.is_dir():
        raise InferenceError("file path is a directory")
    return candidate


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="BisCode SLM")
    app.state.engine = engine

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return PAGE

    @app.get("/v1/models")
    def models() -> dict[str, object]:
        return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(request: ChatRequest) -> dict[str, object]:
        user_text = next((message.content for message in reversed(request.messages) if message.role == "user"), "")
        try:
            prefix = completion_prefix(user_text)
            result = generate(
                engine.model,
                engine.tokenizer,
                prefix,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
            )
        except InferenceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": "codeslm-local",
            "object": "chat.completion",
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": prefix + result.text},
                    "finish_reason": "stop" if result.stopped_on_eos else "length",
                }
            ],
        }

    @app.post("/api/save")
    def save(request: SaveRequest) -> dict[str, str]:
        try:
            destination = safe_destination(request.project, request.path)
        except InferenceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(request.content, encoding="utf-8")
        return {"path": str(destination)}

    return app


def load_engine(root: Path, device_name: str) -> Engine:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise InferenceError("CUDA was requested but is not available")
    model = load_model(
        root / "configs/model/base.yaml",
        root / "checkpoints/base-one-pass/step_00000705.pt",
        device,
    )
    tokenizer = CodeTokenizer.load(root / "tokenizer/codeparrot-32k")
    return Engine(model=model, tokenizer=tokenizer, device=device)


PAGE = """<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<title>BisCode</title>
<style>
  body { margin: 0; font-family: sans-serif; background: #f6f5f2; color: #1c1b19; }
  main { max-width: 760px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 28px; margin: 0 0 8px; }
  p { line-height: 1.6; }
  label { display: block; margin: 18px 0 6px; font-weight: 600; }
  textarea, input { width: 100%; box-sizing: border-box; font: 16px/1.5 ui-monospace, monospace; padding: 10px; border: 1px solid #c8c4bc; background: white; }
  textarea { min-height: 110px; }
  button { margin-top: 12px; padding: 8px 14px; border: 1px solid #1c1b19; background: #1c1b19; color: white; font: inherit; }
  pre { white-space: pre-wrap; background: white; border: 1px solid #c8c4bc; padding: 12px; min-height: 80px; }
  .note { background: #fff4d6; border: 1px solid #e2c56a; padding: 12px 14px; }
</style>
</head>
<body>
<main>
  <h1>BisCode</h1>
  <p class="note">این مدل دستیار گفتگومحور نیست. درخواستت را به یک پیشوند کد تبدیل می‌کند و ادامه‌اش را می‌نویسد. خروجی این چک‌پوینت اغلب ناقص است و خودش فایل پروژه را عوض نمی‌کند.</p>
  <label for="ask">چه کدی می‌خواهی؟</label>
  <textarea id="ask">یک تابع ماشین‌حساب که جمع و تفریق و ضرب و تقسیم را انجام دهد</textarea>
  <button id="go" type="button">بساز</button>
  <label for="out">خروجی</label>
  <pre id="out"></pre>
  <label for="project">پوشه پروژه</label>
  <input id="project" value="">
  <label for="file">مسیر فایل داخل همان پوشه</label>
  <input id="file" value="calculator.py">
  <button id="save" type="button">ذخیره در فایل</button>
  <p id="status"></p>
  <h2>اتصال به VS Code</h2>
  <p>افزونه Continue را نصب کن و در تنظیماتش این مدل را بگذار. آدرس سرور باید همین باشد: <code>http://127.0.0.1:8000/v1</code></p>
  <pre>name: BisCode SLM
provider: openai
model: codeslm-168m
apiBase: http://127.0.0.1:8000/v1
apiKey: local</pre>
</main>
<script>
const out = document.querySelector("#out");
const status = document.querySelector("#status");
document.querySelector("#go").onclick = async () => {
  status.textContent = "در حال ساخت...";
  const response = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({messages: [{role: "user", content: document.querySelector("#ask").value}]})
  });
  const body = await response.json();
  if (!response.ok) { status.textContent = body.detail || "خطا"; return; }
  out.textContent = body.choices[0].message.content;
  status.textContent = "";
};
document.querySelector("#save").onclick = async () => {
  const response = await fetch("/api/save", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      project: document.querySelector("#project").value,
      path: document.querySelector("#file").value,
      content: out.textContent
    })
  });
  const body = await response.json();
  status.textContent = response.ok ? "ذخیره شد: " + body.path : (body.detail || "ذخیره نشد");
};
</script>
</body>
</html>
"""
