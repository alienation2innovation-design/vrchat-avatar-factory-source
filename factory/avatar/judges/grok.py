"""xAI Grok image prescreen using the same six-panel review prompt."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
from urllib.request import Request, urlopen

API_URL = "https://api.x.ai/v1/responses"
DEFAULT_MODEL = "grok-4.7"


def _unavailable(reason: str) -> dict:
    return {"judge": "torso-prescreen", "family": "xai",
            "verdict": "UNAVAILABLE", "verdict_source": "grok",
            "reason": str(reason)}


def _default_transport(request: Request, timeout: int) -> dict:
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed xAI URL
        return json.loads(response.read().decode("utf-8"))


def _response_text(payload: dict) -> str | None:
    chunks = []
    for item in payload.get("output", []):
        if not isinstance(item, dict):
            continue
        for part in item.get("content", []):
            if isinstance(part, dict) and part.get("type") == "output_text":
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    return "\n".join(chunks).strip() or None


def judge(prompt: str, image_paths, *, api_key: str | None = None,
          model: str | None = None, transport=None, timeout: int = 1200) -> dict:
    """Run Grok on exactly six board panels; fail closed on every ambiguity."""
    key = os.environ.get("XAI_API_KEY") if api_key is None else api_key
    if not key:
        return _unavailable("XAI_API_KEY is absent")
    paths = [Path(path) for path in image_paths]
    if len(paths) != 6:
        return _unavailable("the Grok prescreen requires exactly six board panels")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        return _unavailable("board panel is missing: " + ", ".join(missing))
    content = [{"type": "input_text", "text": str(prompt)}]
    try:
        for path in paths:
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "input_image",
                            "image_url": f"data:{mime};base64,{encoded}",
                            "detail": "high"})
        payload = {"model": model or os.environ.get("XAI_VISION_MODEL", DEFAULT_MODEL),
                   "input": [{"role": "user", "content": content}]}
        request = Request(API_URL, data=json.dumps(payload).encode("utf-8"),
                          headers={"Authorization": f"Bearer {key}",
                                   "Content-Type": "application/json"},
                          method="POST")
        raw = (transport or _default_transport)(request, int(timeout))
        text = _response_text(raw if isinstance(raw, dict) else {})
    except Exception as exc:  # noqa: BLE001 - external judge is fail-closed
        return _unavailable(f"xAI request failed: {exc}")
    if not text:
        return _unavailable("xAI response had no machine-readable output_text")
    final = [line.strip().strip("` ") for line in text.splitlines()
             if line.strip()]
    verdict = final[-1] if final else ""
    if verdict not in {"PRESCREEN_PASS", "PRESCREEN_FAIL"}:
        return _unavailable("xAI response had no machine-readable final verdict")
    return {"judge": "torso-prescreen", "family": "xai",
            "verdict": verdict, "verdict_source": "grok",
            "model": payload["model"], "image_count": len(paths),
            "reasons": text[-1800:]}
