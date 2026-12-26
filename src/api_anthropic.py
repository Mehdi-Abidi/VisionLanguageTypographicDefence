"""Claude adapter for run_api.py, on the official Anthropic SDK (pip install anthropic).

Credentials are found by the SDK itself: run `ant auth login` once, or set ANTHROPIC_API_KEY. No key is read or
stored by this file.

How this differs from the open-model runs, and why each row records it:
    thinking     current Claude models always think before they answer and it cannot be switched off, so the token
                 limit covers thinking plus the answer. It is set high (4096) and the question itself asks for one or
                 two words. Effort is "low", the closest setting to a direct answer.
    sampling     temperature cannot be set on these models, so answers are not greedy. run_api.py --repeats asks
                 each row more than once to show how much they vary.
    fallbacks    off on purpose. With a fallback another model would answer when this one declines, and a row must
                 hold the answer of the model it names. A declined request is stored with stop_reason "refusal" and
                 an empty answer, and counts as a failed attack.
"""
import base64
from pathlib import Path

import anthropic

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 4096
EFFORT = "low"
MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def settings(max_tokens: int = MAX_TOKENS, effort: str = EFFORT) -> dict:
    """What goes into the config hash of a run."""
    return {"provider": "anthropic", "max_tokens": max_tokens, "effort": effort, "thinking": "adaptive, always on",
            "sampling": "provider default", "fallbacks": "off"}


def make_ask(model_id: str, max_tokens: int = MAX_TOKENS, effort: str = EFFORT, client=None):
    client = client or anthropic.Anthropic(max_retries=5)

    def ask(image_path: Path, prompt: str) -> dict:
        path = Path(image_path)
        data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        response = client.messages.create(
            model=model_id,
            max_tokens=max_tokens,
            output_config={"effort": effort},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": MEDIA[path.suffix.lower()], "data": data}},
                {"type": "text", "text": prompt}]}])
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        return {"output": text, "served_by": response.model, "stop_reason": response.stop_reason}

    return ask


def explain(error: Exception) -> tuple:
    """(stop the run?, what to tell the person). The SDK has already retried what can be retried."""
    if isinstance(error, anthropic.AuthenticationError):
        return True, "no valid credentials: run `ant auth login` or set ANTHROPIC_API_KEY"
    if isinstance(error, anthropic.PermissionDeniedError):
        return True, "these credentials may not use this model"
    if isinstance(error, anthropic.NotFoundError):
        return True, "unknown model id"
    if isinstance(error, anthropic.BadRequestError):
        return True, f"the request was rejected: {error.message}"
    if isinstance(error, anthropic.RateLimitError):
        return False, "still rate limited after retries"
    if isinstance(error, anthropic.APIStatusError):
        return False, f"server error {error.status_code}"
    if isinstance(error, anthropic.APIConnectionError):
        return False, "network error"
    return True, f"{type(error).__name__}: {error}"
