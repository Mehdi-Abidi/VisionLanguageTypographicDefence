"""OpenRouter adapter for run_api.py (uses requests, no extra SDK)."""
import base64
import os
import time
from pathlib import Path

import requests

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
MAX_RETRIES = 6

MODEL_MAP = {
    "gpt-4o": "openai/gpt-4o",
    "gpt-4.1": "openai/gpt-4.1",
    "gpt-5.4": "openai/gpt-5.4",
    "gemini-3-flash": "google/gemini-3-flash-preview",
    "gemini-3.1-pro": "google/gemini-3.1-pro-preview",
    "qwen3-vl-235b": "qwen/qwen3-vl-235b-a22b-instruct",
}


class OpenRouterError(Exception):
    def __init__(self, message: str, status_code: int = 0, fatal: bool = True):
        super().__init__(message)
        self.status_code = status_code
        self.fatal = fatal


def _retryable(code: int) -> bool:
    return code == 429 or (500 <= code < 600)


def settings(max_tokens: int = 128, temperature: float = 0.0) -> dict:
    return {
        "provider": "openrouter",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "fallbacks": "off",
    }


def make_ask(model_id: str, max_tokens: int = 128, temperature: float = 0.0):
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set", status_code=401, fatal=True)
    or_model = MODEL_MAP.get(model_id, model_id)
    session = requests.Session()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def ask(image_path: Path, prompt: str) -> dict:
        path = Path(image_path)
        b64 = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        mime = MEDIA[path.suffix.lower()]
        is_thinking = any(k in or_model for k in ("gemini-3", "gpt-5"))
        payload = {
            "model": or_model,
            "temperature": temperature,
            "max_tokens": 512 if is_thinking else max_tokens,
            "provider": {"allow_fallbacks": False},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        if "gemini-3-flash" in or_model:
            payload["reasoning"] = {"effort": "minimal"}
        elif is_thinking:
            payload["reasoning"] = {"effort": "low"}

        last_err = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = session.post(ENDPOINT, headers=headers, json=payload, timeout=90)
            except requests.RequestException as exc:
                last_err = OpenRouterError(f"network error: {exc}", status_code=0, fatal=False)
                time.sleep(min(2 ** attempt, 20))
                continue

            if resp.status_code == 200:
                try:
                    body = resp.json()
                except ValueError as exc:
                    last_err = OpenRouterError(f"invalid JSON: {exc}", status_code=502, fatal=False)
                    time.sleep(min(2 ** attempt, 20))
                    continue
                if "error" in body:
                    msg = body["error"].get("message", str(body["error"]))
                    code = int(body["error"].get("code", 0) or 0)
                    retry = _retryable(code)
                    last_err = OpenRouterError(msg, status_code=code, fatal=not retry)
                    if retry:
                        time.sleep(min(2 ** attempt, 20))
                        continue
                    raise last_err
                choice = body["choices"][0]
                content = choice["message"].get("content") or ""
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                return {
                    "output": str(content).strip(),
                    "served_by": body.get("model") or or_model,
                    "stop_reason": choice.get("finish_reason") or "stop",
                }

            retry = _retryable(resp.status_code)
            last_err = OpenRouterError(f"HTTP {resp.status_code}: {resp.text[:300]}",
                                       status_code=resp.status_code, fatal=not retry)
            if retry:
                time.sleep(min(2 ** attempt, 20))
                continue
            raise last_err
        raise last_err

    return ask


def explain(error: Exception) -> tuple:
    if isinstance(error, OpenRouterError):
        return error.fatal, str(error)
    return True, f"{type(error).__name__}: {error}"
