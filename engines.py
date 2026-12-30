"""Inference engines for AI Studio - no Hugging Face API involved.

1. ``CloudflareEngine`` - Cloudflare Workers AI REST API. Every account gets 10,000 Neurons per
   day free (no card). Models: FLUX.1 schnell (fixed 1024x1024, ~57 images/day), FLUX.2 [klein] 4B
   (any size up to 1920, ~96 images/day at 1 MP), SDXL Lightning (negative prompts), FLUX.2 [dev]
   (premium, a few images/day), Lucid Origin.

2. ``ColabEngine`` - the user runs ``colab/colab_gpu_server.ipynb`` in Google Colab (free T4 GPU),
   which starts a Gradio server with a public https://*.gradio.live link. The Streamlit app calls
   that link with ``gradio_client``. Google offers no API to start a Colab session, so the notebook
   must be opened and run by a logged-in Google user; after that the app only needs the link.

Both engines raise ``EngineError`` with a readable message and an actionable ``hint``.
"""
from __future__ import annotations

import base64
import io
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests
from PIL import Image

CF_API = "https://api.cloudflare.com/client/v4"
FREE_NEURONS_PER_DAY = 10_000


class EngineError(Exception):
    """Raised when a generation fails; ``hint`` tells the user what to do next."""

    def __init__(self, message: str, hint: str | None = None, status: int | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.status = status


@dataclass
class ImageResult:
    image: Image.Image
    seed: int | None
    model: str
    engine: str
    elapsed: float
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Cloudflare Workers AI model catalogue (schemas from the Cloudflare docs, Dec 2026)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CFModel:
    id: str
    label: str
    steps_param: str             # "steps" (FLUX) or "num_steps" (SDXL-style models)
    steps: tuple[int, int, int]  # min, max, default
    guidance: tuple[float, float, float] | None  # (min, max, default) or None when not supported
    negative: bool
    configurable_size: bool      # accepts width/height
    multipart: bool               # form-data instead of JSON
    cost: str                    # Neurons per image, in words
    images_per_day: int | None   # rough estimate inside the free 10,000 Neurons
    license: str


CF_MODELS: list[CFModel] = [
    CFModel(
        "@cf/black-forest-labs/flux-1-schnell", "FLUX.1 schnell - fast, fixed 1024x1024, cheapest",
        "steps", (1, 8, 4), None, False, False, False,
        "172.8 Neurons per image at 4 steps (19.2 + steps x 38.4)", 57,
        "Apache-2.0, commercial use allowed",
    ),
    CFModel(
        "@cf/black-forest-labs/flux-2-klein-4b", "FLUX.2 klein 4B - any size up to 1920, 4 steps",
        "steps", (4, 4, 4), (1.0, 10.0, 4.0), False, True, True,
        "104.2 Neurons per first megapixel, 104.2 per extra MP", 96,
        "Apache-2.0 (check the model page's Terms)",
    ),
    CFModel(
        "@cf/bytedance/stable-diffusion-xl-lightning", "SDXL Lightning - fast, supports negative prompts",
        "num_steps", (1, 20, 4), (1.0, 30.0, 7.5), True, True, False,
        "billed per 512px tile and per step, 4 steps by default (see pricing page)", None,
        "ByteDance SDXL-Lightning, check licence on the model page",
    ),
    CFModel(
        "@cf/leonardo/lucid-origin", "Lucid Origin (Leonardo) - prompt-accurate, good with text",
        "num_steps", (1, 40, 4), (0.0, 10.0, 4.5), False, True, False,
        "see pricing page (partner model)", None,
        "Leonardo.AI partner model, check Terms on the model page",
    ),
    CFModel(
        "@cf/black-forest-labs/flux-2-dev", "FLUX.2 dev - premium quality, expensive",
        "steps", (1, 50, 8), None, False, True, True,
        "18.75 Neurons per 512px input tile per step + 37.5 per output tile per step: "
        "1024x1024 at 20 steps is ~3,000 Neurons", 3,
        "Non-commercial FLUX.2 [dev] licence",
    ),
]
CF_MODEL_BY_ID = {m.id: m for m in CF_MODELS}

# The Colab notebook's model switch; the app only needs to know what parameters it accepts.
COLAB_MODELS = ["sdxl", "sd15", "flux-schnell"]
COLAB_LABELS = {
    "sdxl": "SDXL Base 1.0 (default, good quality, negative prompts OK)",
    "sd15": "SD 1.5 (fastest, lower quality)",
    "flux-schnell": "FLUX.1 schnell quantised (slowest on a free T4, 4 steps, ignores negative prompt)",
}


# --------------------------------------------------------------------------
# Error translation
# --------------------------------------------------------------------------

def classify_exception(exc: Exception, engine: str) -> EngineError:
    status: int | None = None
    body = ""
    resp = getattr(exc, "response", None)
    if resp is not None:
        status = getattr(resp, "status_code", None)
        try:
            body = (resp.text or "")[:700]
        except Exception:
            body = ""
    msg = str(exc)
    low = (msg + " " + body).lower()
    is_colab = "Colab" in engine

    # ---- shared network problems
    if is_colab and ("fetch config" in low or "could not fetch" in low or "not a valid gradio" in low):
        return EngineError(
            "No Gradio server answers at that address.",
            hint="Make sure the Colab notebook's last cell finished starting and that you copied the complete "
                 "https://...gradio.live link (it changes on every Colab run). Re-run the launch cell if needed.",
        )
    if ("connection" in low or "name or service" in low or "ssl" in low or "all connection attempts failed" in low
            or "max retries" in low or "connecterror" in low):
        if is_colab:
            return EngineError(
                "The Colab server is unreachable at that address.",
                hint="Make sure the notebook cell is still running in Colab and that you pasted the https://...gradio.live "
                     "link exactly. Every Colab run gets a new link, so re-run the launch cell and paste the new one.",
            )
        return EngineError(
            "Network problem reaching Cloudflare.",
            hint="Check the internet connection from this app and try again.",
        )
    if "timeout" in low or "timed out" in low:
        return EngineError(
            "The generation timed out.",
            hint="Lower the size or steps, or retry when the service is less busy.",
        )

    # ---- Colab specific
    if "out of memory" in low or "cuda error" in low or "cublas" in low:
        return EngineError(
            "Colab ran out of GPU memory while loading or running the model.",
            hint="In Colab: Runtime > Disconnect and delete runtime, re-run the notebook with SDXL or SD 1.5 instead of "
                 "FLUX, or generate smaller images.",
        )
    if is_colab and ("invalid prompt" in low or "validation" in low or "apprunner" in low):
        return EngineError(
            "The Colab server rejected the request.",
            hint=f"Details: {msg[:300]} Make sure the notebook and this app use the same /generate API.",
        )

    # ---- Cloudflare Workers AI (REST errors carry {"success": false, "errors": [...]})
    if status in (400, 422) or ("invalid" in low and "parameter" in low) or ("workers ai" in low and "validation" in low):
        return EngineError(
            "Cloudflare rejected a parameter (size must be a multiple of 64, steps within the model's range...).",
            hint=f"Details: {msg[:300]} Use the preset sizes and the model's default steps.",
            status=status,
        )
    if status == 401 or "unauthorized" in low or "invalid token" in low or "authentication error" in low:
        return EngineError(
            "Cloudflare rejected the API token.",
            hint="Create a token at dash.cloudflare.com/profile/api-tokens (Custom token: Account -> Workers AI -> Read) "
                 "and paste it in the sidebar. Check that it is complete and not expired.",
            status=401,
        )
    if status == 403 or "forbidden" in low or "permission" in low or "not authorized" in low:
        return EngineError(
            "The token has no access to Workers AI for this account.",
            hint="Edit the token: Account permissions must include Workers AI -> Read (and the account must be selected "
                 "under Account Resources). If the error persists, use Workers AI -> Edit.",
            status=403,
        )
    if status == 404 or "not found" in low or "unknown model" in low or "model_not_found" in low:
        return EngineError(
            "The model id or account was not found.",
            hint="Check the Account ID (32 hex characters, dash.cloudflare.com home page, right column) and pick a model "
                 "from the list. Custom ids must be the full '@cf/...' string.",
            status=404,
        )
    if status == 429 or "rate limit" in low or "too many requests" in low:
        return EngineError(
            "Cloudflare rate-limited the request (Workers AI allows 720 text-to-image requests per minute).",
            hint="Wait a few seconds and retry; generate fewer images per batch.",
            status=429,
        )
    if ("neurons" in low and ("exceed" in low or "limit" in low)) or ("free tier" in low and "exceed" in low):
        return EngineError(
            "The daily free Neurons allowance is used up.",
            hint="The 10,000 free Neurons per day reset at 00:00 UTC. Lower steps/size or switch to the Google Colab engine.",
        )
    if status in (500, 502, 503, 504) or "internal server error" in low or "bad gateway" in low:
        return EngineError(
            "Cloudflare Workers AI is temporarily unavailable.",
            hint="Retry in a minute; if it persists, check cloudflarestatus.com.",
            status=status,
        )
    if status == 402 or ("payment" in low and "required" in low):
        return EngineError(
            "Cloudflare requires billing for this request.",
            hint="The free allowance may be exhausted for this account; check Workers AI usage in the dashboard.",
            status=402,
        )
    return EngineError(f"{type(exc).__name__}: {msg[:400]}")


# --------------------------------------------------------------------------
# Engine 1: Cloudflare Workers AI
# --------------------------------------------------------------------------

class _HTTPError(Exception):
    """Carries a requests.Response so ``classify_exception`` can read status and body."""

    def __init__(self, response: requests.Response):
        super().__init__(f"HTTP {response.status_code}: {response.text[:300]}")
        self.response = response


class CloudflareEngine:
    name = "Cloudflare Workers AI"

    def __init__(self, account_id: str, api_token: str, timeout: float = 120):
        self.account_id = (account_id or "").strip()
        self.api_token = (api_token or "").strip()
        self.timeout = timeout

    def _url(self, model_id: str) -> str:
        return f"{CF_API}/accounts/{self.account_id}/ai/run/{model_id}"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_token}"}

    # -- credentials -------------------------------------------------------
    def verify(self) -> tuple[dict[str, Any] | None, str | None]:
        """Return (info, error). Calls two read-only endpoints with the same token."""
        try:
            tok = requests.get(f"{CF_API}/user/tokens/verify", headers=self._headers(), timeout=20)
            tok_json = tok.json()
            if not tok_json.get("success", False) or (tok_json.get("result") or {}).get("status") != "active":
                return None, "The token is not active (invalid, expired or revoked)."
            models = requests.get(
                f"{CF_API}/accounts/{self.account_id}/ai/models/search", headers=self._headers(), timeout=20,
            )
            models_json = models.json()
            if not models_json.get("success", False):
                errors = models_json.get("errors") or []
                message = errors[0].get("message") if errors else "Account not accessible with this token."
                return None, f"{message} Check the Account ID and give the token Workers AI -> Read permission."
            ids = [m.get("id", "") for m in models_json.get("result", [])]
            image_models = [i for i in ids if any(key in i for key in ("flux", "diffusion", "lucid", "phoenix"))]
            return {"count": len(ids), "image_models": image_models[:12]}, None
        except requests.RequestException as exc:
            err = classify_exception(exc, self.name)
            return None, err.message + (f" {err.hint}" if err.hint else "")
        except ValueError as exc:  # non-JSON answer
            return None, f"Unexpected answer from Cloudflare: {exc}"

    # -- images --------------------------------------------------------------
    def generate_images(
        self,
        prompt: str,
        *,
        model: str,
        negative_prompt: str | None = None,
        width: int = 1024,
        height: int = 1024,
        steps: int | None = None,
        guidance: float | None = None,
        seed: int | None = None,
        n: int = 1,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> list[ImageResult]:
        spec = CF_MODEL_BY_ID.get(model)
        width, height = _snap(width, 64), _snap(height, 64)
        if spec and not spec.configurable_size:
            width, height = 1024, 1024
        steps_param = spec.steps_param if spec else "steps"
        results: list[ImageResult] = []
        for i, s in enumerate(_seed_list(seed, n)):
            if on_progress:
                on_progress(i, n, f"Generating image {i + 1} of {n} with {model.split('/')[-1]}")
            t0 = time.time()
            if spec:  # clamp to the model's documented range (klein is fixed at 4, schnell max 8, ...)
                steps = max(spec.steps[0], min(spec.steps[1], int(steps or spec.steps[2])))
            payload: dict[str, Any] = {"prompt": prompt[:2048], steps_param: int(steps or 4)}
            if seed:
                payload["seed"] = int(s)
            if spec and spec.configurable_size:
                payload["width"], payload["height"] = int(width), int(height)
            if spec and spec.negative and negative_prompt:
                payload["negative_prompt"] = negative_prompt
            if spec and spec.guidance and guidance is not None:
                payload["guidance"] = float(guidance)
            try:
                if spec and spec.multipart:
                    resp = requests.post(self._url(model), headers=self._headers(),
                                         data={k: str(v) for k, v in payload.items()}, timeout=self.timeout)
                else:
                    resp = requests.post(self._url(model), headers=self._headers(), json=payload, timeout=self.timeout)
            except requests.RequestException as exc:
                raise classify_exception(exc, self.name) from exc
            if resp.status_code != 200:
                raise classify_exception(_HTTPError(resp), self.name)
            image = _cf_decode(resp)
            results.append(ImageResult(image, int(s) if seed else None, model, self.name, time.time() - t0,
                                       {"payload": payload}))
        return results


def _cf_decode(resp: requests.Response) -> Image.Image:
    ctype = resp.headers.get("Content-Type", "")
    if ctype.startswith("image/"):
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    try:
        data = resp.json()
    except ValueError as exc:
        raise EngineError(f"Unexpected answer from Cloudflare: {resp.text[:200]}") from exc
    if not data.get("success", True):
        errors = data.get("errors") or []
        message = errors[0].get("message") if errors else "Unknown Workers AI error"
        raise classify_exception(RuntimeError(message), "Cloudflare Workers AI")
    result = data.get("result")
    if isinstance(result, dict) and isinstance(result.get("image"), str):
        return Image.open(io.BytesIO(base64.b64decode(result["image"]))).convert("RGB")
    if isinstance(result, dict) and isinstance(result.get("image"), (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(result["image"]))).convert("RGB")
    raise EngineError(f"Unexpected Workers AI answer shape: {str(data)[:200]}")


# --------------------------------------------------------------------------
# Engine 2: free Google Colab GPU via the companion notebook (Gradio share link)
# --------------------------------------------------------------------------

class ColabEngine:
    name = "Google Colab"

    def __init__(self, url: str):
        from gradio_client import Client  # heavy import, only when needed
        self.url = url.strip().rstrip("/")
        if not self.url.startswith("http"):
            raise EngineError("Paste the full https://...gradio.live address printed by the notebook.")
        try:
            self.client = Client(self.url, verbose=False)
        except Exception as exc:  # noqa: BLE001
            raise classify_exception(exc, self.name) from exc

    def generate_images(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        width: int = 1024,
        height: int = 1024,
        steps: int | None = None,
        guidance: float | None = None,
        seed: int | None = None,
        n: int = 1,
        on_progress: Callable[[int, int, str], None] | None = None,
        **_: Any,
    ) -> list[ImageResult]:
        width, height = _snap(width, 64), _snap(height, 64)
        results: list[ImageResult] = []
        for i, s in enumerate(_seed_list(seed, n)):
            if on_progress:
                on_progress(i, n, f"Generating image {i + 1} of {n} on your Colab GPU")
            t0 = time.time()
            try:
                out = self.client.predict(
                    prompt[:2048], negative_prompt or "", int(width), int(height), int(steps or 25),
                    float(guidance if guidance is not None else 6.0), int(s), api_name="/generate",
                )
            except Exception as exc:  # noqa: BLE001
                raise classify_exception(exc, self.name) from exc
            image, used_seed = _parse_colab_output(out, s)
            results.append(ImageResult(image, used_seed, "colab", self.name, time.time() - t0, {}))
        return results


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _seed_list(seed: int | None, n: int) -> list[int]:
    if seed:
        return [int(seed) + i for i in range(n)]
    return [random.randint(1, 2_000_000_000) for _ in range(n)]


def _snap(value: int, step: int = 64) -> int:
    return int(round(int(value) / step) * step)


def _to_pil(obj: Any) -> Image.Image:
    try:
        if isinstance(obj, Image.Image):
            return obj
        if isinstance(obj, (bytes, bytearray)):
            return Image.open(io.BytesIO(bytes(obj))).convert("RGB")
        if isinstance(obj, str):
            return Image.open(obj).convert("RGB")
        path = getattr(obj, "path", None)
        if path:
            return Image.open(path).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise EngineError(f"Could not read the generated image file: {exc}") from exc
    raise EngineError(f"Unexpected image payload: {type(obj).__name__}")


def _parse_colab_output(out: Any, requested_seed: int) -> tuple[Image.Image, int | None]:
    """Notebook output is ``(image_path_or_PIL, seed)``; be tolerant about the shape."""
    if isinstance(out, (list, tuple)):
        first = out[0] if out else None
        seed = int(out[1]) if len(out) > 1 and isinstance(out[1], (int, float)) else None
    else:
        first, seed = out, None
    return _to_pil(first), seed if seed is not None else requested_seed
