"""AI Studio - images and logos from Cloudflare Workers AI (free Neurons) or your own free Google Colab GPU.

No Hugging Face inference API is used. Two engines, switched in the sidebar:

* Cloudflare Workers AI  - REST calls to api.cloudflare.com; every account gets 10,000 Neurons per day free.
* Google Colab          - the user runs colab/colab_gpu_server.ipynb on a free T4 GPU and pastes the
                          https://*.gradio.live link; the app calls that Gradio server with gradio_client.

Run locally
-----------
    pip install -r requirements.txt
    streamlit run app.py                 # default port 8501; use --server.port 3000 only if you must

Credentials: type them in the sidebar, or set CF_ACCOUNT_ID / CF_API_TOKEN in the environment or in
.streamlit/secrets.toml. Optional COLAB_NOTEBOOK_URL (a GitHub-hosted copy of the notebook) adds an
"Open in Colab" button.

Deploy
------
Push the folder to GitHub and create a Streamlit Community Cloud app (main file app.py, default port
8501 - do not set server.port in .streamlit/config.toml); add CF_ACCOUNT_ID and CF_API_TOKEN under
Settings -> Secrets. The Colab link is per user, so nothing else is needed for that engine.
"""
from __future__ import annotations

import io
import os
import tempfile
import time
import zipfile
from pathlib import Path

import streamlit as st
from PIL import Image

from engines import (
    CF_MODEL_BY_ID,
    CF_MODELS,
    COLAB_LABELS,
    FREE_NEURONS_PER_DAY,
    CloudflareEngine,
    ColabEngine,
    EngineError,
    ImageResult,
    classify_exception,
)
from prompts import (
    ASPECTS,
    BACKGROUNDS,
    COLOR_PALETTES,
    EXAMPLE_PROMPTS,
    INDUSTRIES,
    LOGO_STYLES,
    NEGATIVE_HINT,
    NEGATIVE_LOGO,
    SHAPES,
    STYLE_PRESETS,
    VIBES,
    build_image_prompt,
    build_logo_prompt,
    build_website_prompt,
    slugify,
)
from utils import make_transparent, now_stamp, save_png, thumbnail, to_png_bytes, upscale

APP_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = APP_DIR / "colab" / "colab_gpu_server.ipynb"


def _writable_output_dir() -> Path:
    """Keep generated files next to the app when possible; hosting platforms with a read-only
    or non-persistent filesystem (Streamlit Community Cloud) get a temp directory instead."""
    candidates = [APP_DIR / "outputs", Path(tempfile.gettempdir()) / "ai-studio-outputs"]
    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write-test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return path
        except OSError:
            continue
    return Path(tempfile.gettempdir())


OUTPUT_DIR = _writable_output_dir()

st.set_page_config(
    page_title="AI Studio",
    page_icon=":material/auto_awesome:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ENGINE_CF = "Cloudflare Workers AI (free tier)"
ENGINE_COLAB = "Google Colab (your free GPU)"
ENGINE_CHOICES = [ENGINE_CF, ENGINE_COLAB]
COLAB_MODEL_ID = "colab"

DEFAULT_STATE = {
    "engine_kind": ENGINE_CF,
    "cf_account": "", "cf_token": "", "cf_info": None, "cf_info_key": None, "cf_error": None,
    "colab_url": "", "colab_status": None,
    "img_results": [], "logo_results": [], "site_results": [], "history": [],
}
for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def secret(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return ""


def cf_credentials() -> tuple[str, str]:
    account = (st.session_state.cf_account or "").strip() or secret("CF_ACCOUNT_ID")
    token = (st.session_state.cf_token or "").strip() or secret("CF_API_TOKEN")
    return account, token


def is_colab() -> bool:
    return st.session_state.engine_kind == ENGINE_COLAB


def show_error(err: EngineError) -> None:
    st.error(err.message)
    if err.hint:
        st.info(err.hint)


@st.cache_resource(show_spinner=False)
def get_engine(kind: str, account: str, token: str, colab_url: str):
    if kind == ENGINE_CF:
        return CloudflareEngine(account, token)
    return ColabEngine(colab_url)


def build_engine():
    """Create (or fetch) the engine for the current sidebar settings; render a friendly error otherwise."""
    try:
        if is_colab():
            if not st.session_state.colab_url.strip():
                st.warning("Paste the gradio.live link from your Colab notebook first (sidebar).")
                return None
            return get_engine(ENGINE_COLAB, "", "", st.session_state.colab_url)
        account, token = cf_credentials()
        if not (account and token):
            st.warning("Cloudflare Account ID and API token are needed (sidebar), or set CF_ACCOUNT_ID / CF_API_TOKEN.")
            return None
        return get_engine(ENGINE_CF, account, token, "")
    except EngineError as err:
        show_error(err)
    except Exception as exc:  # noqa: BLE001
        show_error(classify_exception(exc, st.session_state.engine_kind))
    return None


# -- per-model parameter profile --------------------------------------------

def model_picker(key: str) -> str:
    """Cloudflare: pick from the catalogue or type a custom id. Colab: the notebook decides."""
    if is_colab():
        st.caption("Model is chosen in the Colab notebook (MODEL = sdxl, sd15 or flux-schnell). "
                   "SDXL / SD 1.5 use guidance and negative prompts; FLUX.1 schnell ignores them and clamps steps to 4.")
        return COLAB_MODEL_ID
    labels = [m.label for m in CF_MODELS] + ["Custom model id..."]
    choice = st.selectbox("Image model", labels, key=f"{key}_choice",
                          help="Every model is billed in Neurons; the free daily allowance is 10,000.")
    if choice != "Custom model id...":
        return CF_MODELS[labels.index(choice)].id
    return st.text_input("Model id (@cf/...)", value=CF_MODELS[0].id, key=f"{key}_custom").strip()


def spec_for(model_id: str):
    return CF_MODEL_BY_ID.get(model_id)


def model_notes(model_id: str) -> None:
    spec = spec_for(model_id)
    if spec:
        per_day = f"about {spec.images_per_day} images a day within the free 10,000 Neurons" if spec.images_per_day else "cost on the pricing page"
        st.caption(f"{spec.id} - {spec.cost} - roughly {per_day}. Licence: {spec.license}.")
    elif is_colab():
        for key, text in COLAB_LABELS.items():
            st.caption(f"{key}: {text}")


def steps_range(model_id: str) -> tuple[int, int, int]:
    spec = spec_for(model_id)
    if spec:
        return spec.steps
    return (1, 50, 25)


def guidance_for(model_id: str) -> tuple[float, float, float] | None:
    spec = spec_for(model_id)
    if spec:
        return spec.guidance
    return (0.0, 15.0, 6.0)  # Colab: SDXL / SD 1.5 use guidance


def supports_negative(model_id: str) -> bool:
    spec = spec_for(model_id)
    return spec.negative if spec else True


def configurable_size(model_id: str) -> bool:
    spec = spec_for(model_id)
    return spec.configurable_size if spec else True


# -- results ----------------------------------------------------------------

def remember(results: list[ImageResult], kind: str, prompt: str) -> None:
    for i, r in enumerate(results):
        uid = f"{int(time.time() * 1000)}_{i}"
        r.meta["uid"] = uid
        path = save_png(r.image, OUTPUT_DIR / f"{now_stamp()}-{slugify(kind)}-{slugify(r.model)}-{i}.png")
        r.meta["path"] = str(path)
        st.session_state.history.insert(0, {
            "uid": uid, "kind": kind, "prompt": prompt, "seed": r.seed, "model": r.model,
            "engine": r.engine, "path": str(path), "elapsed": r.elapsed, "when": time.strftime("%H:%M"),
        })
    st.session_state.history = st.session_state.history[:40]


def ensure_bytes(r: ImageResult) -> None:
    if "png" not in r.meta:
        r.meta["png"] = to_png_bytes(r.image)


def zip_results(results: list[ImageResult]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, r in enumerate(results):
            ensure_bytes(r)
            zf.writestr(f"{slugify(r.model)}-{r.seed}-{i}.png", r.meta["png"])
    return buf.getvalue()


def render_results(results: list[ImageResult], key_prefix: str, zip_name: str,
                   transparent: bool = False, reuse_seed: bool = True) -> None:
    cols = st.columns(len(results))
    for i, r in enumerate(results):
        with cols[i]:
            st.image(r.image, use_container_width=True)
            st.caption(f"seed {r.seed} - {r.elapsed:.1f}s - {r.image.width}x{r.image.height}")
            ensure_bytes(r)
            uid = r.meta.get("uid", f"{i}")
            fname = f"{slugify(r.model)}-{r.seed}-{i}.png"
            b1, b2 = st.columns(2)
            b1.download_button("Download PNG", r.meta["png"], fname, "image/png", key=f"{key_prefix}_dl_{uid}")
            if "png2x" not in r.meta:
                r.meta["png2x"] = to_png_bytes(upscale(r.image, 2))
            b2.download_button("2x", r.meta["png2x"], f"2x-{fname}", "image/png", key=f"{key_prefix}_dl2_{uid}")
            if transparent:
                if "rgba" not in r.meta:
                    r.meta["rgba"] = make_transparent(r.image)
                rgba = r.meta["rgba"]
                frac = rgba.getchannel("A").histogram()[0] / float(rgba.width * rgba.height)
                st.download_button("Transparent PNG", to_png_bytes(rgba), f"transparent-{fname}", "image/png",
                                   key=f"{key_prefix}_dl3_{uid}")
                if frac < 0.01:
                    st.warning("Nothing was removed - the background is not plain white. Pick 'White' as background.")
                else:
                    st.caption(f"Transparent PNG: {frac:.0%} of pixels made transparent.")
            if reuse_seed and st.button("Reuse seed", key=f"{key_prefix}_seed_{uid}"):
                st.session_state[f"{key_prefix}_seed_pending"] = int(r.seed or 0)
                st.rerun()
    st.download_button("Download all (ZIP)", zip_results(results), f"{zip_name}.zip", "application/zip",
                       key=f"{key_prefix}_zip")


def seed_control(key_prefix: str) -> int:
    key = f"{key_prefix}_seed"
    pending = st.session_state.pop(f"{key_prefix}_seed_pending", None)
    if pending is not None:
        st.session_state[key] = int(pending)
    return int(st.number_input("Seed (0 = random)", 0, 2147483647, 0, key=key))


def run_image_generation(n: int, **params) -> list[ImageResult] | None:
    engine = build_engine()
    if engine is None:
        return None
    results: list[ImageResult] | None = None
    error: EngineError | None = None
    with st.status(f"Generating {n} image{'s' if n > 1 else ''}...", expanded=True) as status:
        def on_progress(i: int, total: int, text: str) -> None:
            status.write(text)
        try:
            results = engine.generate_images(on_progress=on_progress, n=n, **params)
        except EngineError as err:
            error = err
        except Exception as exc:  # noqa: BLE001
            error = classify_exception(exc, st.session_state.engine_kind)
        if error is None:
            status.update(label="Done", state="complete")
        else:
            status.update(label="Generation failed - see below", state="error")
    if error is not None:
        show_error(error)  # rendered outside the (collapsed) status box so it is always visible
    return results


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.title("AI Studio")
    st.caption("Images and logos from Cloudflare's free Workers AI tier, or from your own free Google Colab GPU.")
    st.markdown("---")

    st.radio(
        "Inference engine", ENGINE_CHOICES, key="engine_kind",
        help="Cloudflare: hosted API, 10,000 free Neurons per day. Colab: your free T4 GPU, started from a notebook.",
    )

    if not is_colab():
        account_env = bool(secret("CF_ACCOUNT_ID"))
        token_env = bool(secret("CF_API_TOKEN"))
        st.text_input("Cloudflare Account ID (32 characters)", key="cf_account",
                      placeholder="from dash.cloudflare.com, right column on the home page")
        st.text_input("Cloudflare API token", type="password", key="cf_token", placeholder="Workers AI -> Read permission")
        account, token = cf_credentials()
        if account and token:
            fingerprint = f"{account}:{token[-6:]}"
            if st.session_state.cf_info_key != fingerprint:
                st.session_state.cf_info, st.session_state.cf_error = CloudflareEngine(account, token).verify()
                st.session_state.cf_info_key = fingerprint
            if st.session_state.cf_info:
                info = st.session_state.cf_info
                st.success(f"Connected to Cloudflare: {info['count']} Workers AI models visible, "
                           f"{len(info['image_models'])} image models.")
                with st.expander("Image models seen"):
                    st.caption(", ".join(info["image_models"]) or "none listed")
            elif st.session_state.cf_error:
                st.warning(f"Credentials not verified: {st.session_state.cf_error}")
            if account_env or token_env:
                st.caption("Account ID / token partly taken from environment or Streamlit secrets.")
        else:
            st.warning("Add your Cloudflare Account ID and an API token (Workers AI -> Read). "
                       "See the Setup & FAQ tab for the two-minute setup.")
        with st.expander("Free tier in one line"):
            st.markdown(
                f"Every Cloudflare account gets **{FREE_NEURONS_PER_DAY:,} Neurons per day** at no charge, no card "
                "needed; usage beyond that is billed per Neuron. Images usually cost 100-300 Neurons each, "
                "so the free allowance is roughly 50-100 images a day depending on the model and size."
            )
    else:
        st.markdown("**Colab GPU server**")
        notebook_url = secret("COLAB_NOTEBOOK_URL")
        if notebook_url:
            st.link_button("Open the notebook in Colab", notebook_url, use_container_width=True)
        if NOTEBOOK_PATH.exists():
            st.download_button("Download the Colab notebook", NOTEBOOK_PATH.read_bytes(),
                               "colab_gpu_server.ipynb", "application/x-ipynb+json", key="dl_notebook",
                               use_container_width=True, help="Upload it at colab.research.google.com (File > Upload notebook).")
        with st.expander("How it works", expanded=False):
            st.markdown(
                "1. In Google Colab (signed in to your Google account): *File > Upload notebook*, pick "
                "`colab_gpu_server.ipynb` (download above), set *Runtime > Change runtime type > T4 GPU*.\n"
                "2. Run the three cells. The last one prints `PUBLIC_URL: https://....gradio.live`.\n"
                "3. Paste that URL below and press Connect. The app then generates on your free GPU.\n\n"
                "Google offers no API to start a Colab session, so opening the notebook is the one manual step. "
                "The link dies with the Colab session: re-run cell 3 and paste the new link."
            )
        st.text_input("Colab server URL (https://....gradio.live)", key="colab_url", placeholder="https://")
        if st.button("Connect to Colab", key="colab_connect", use_container_width=True):
            url = st.session_state.colab_url.strip()
            if not url.startswith("http"):
                st.session_state.colab_status = {"ok": False, "message": "Paste the full https://...gradio.live address."}
            else:
                try:
                    ColabEngine(url)
                    st.session_state.colab_status = {"ok": True, "message": f"Connected to {url}"}
                except EngineError as err:
                    st.session_state.colab_status = {"ok": False, "message": err.message + (f" {err.hint}" if err.hint else "")}
        status = st.session_state.colab_status
        if status:
            (st.success if status["ok"] else st.error)(status["message"])

    if st.session_state.history:
        st.markdown("---")
        st.caption(f"{len(st.session_state.history)} generation(s) this session, files kept in outputs/")

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------

st.title("AI Studio")
account, token = cf_credentials()
configured = bool(st.session_state.colab_url.strip()) if is_colab() else bool(account and token)
if not configured:
    st.warning("Not connected yet. Use the sidebar: Cloudflare Account ID + API token, or the Colab link.")

tab_image, tab_logo, tab_site, tab_help = st.tabs(["Image", "Logo", "Website mockup", "Setup & FAQ"])

# ---- Image ------------------------------------------------------------------
with tab_image:
    st.subheader("Text to image")
    model_id = model_picker("img")
    model_notes(model_id)
    st.text_area("Describe the image", height=110, key="img_prompt",
                 placeholder="A matte ceramic coffee cup on a wooden table beside a linen napkin, warm morning light")
    picked = st.pills("Or start from an example", list(EXAMPLE_PROMPTS), selection_mode="single", key="img_example")
    if picked:
        st.caption(EXAMPLE_PROMPTS[picked])
        if st.button("Use this example", key="img_use_example"):
            st.session_state.img_prompt = EXAMPLE_PROMPTS[picked]
            st.rerun()
    c1, c2, c3 = st.columns([1.4, 1.4, 0.6])
    style = c1.selectbox("Style", list(STYLE_PRESETS), key="img_style")
    free_size = configurable_size(model_id)
    aspect_label = c2.selectbox("Aspect ratio", list(ASPECTS), key="img_aspect",
                                disabled=not free_size, help="FLUX.1 schnell always returns 1024x1024.")
    n_images = c3.selectbox("Images", [1, 2, 3, 4], key="img_n")
    if not free_size:
        st.caption("This model always returns 1024x1024; the aspect ratio box is ignored.")
        width, height = 1024, 1024
    elif aspect_label == "Custom size":
        cw1, cw2 = st.columns(2)
        width = int(cw1.number_input("Width (px)", 256, 1920, 1024, step=64, key="img_w"))
        height = int(cw2.number_input("Height (px)", 256, 1920, 1024, step=64, key="img_h"))
    else:
        width, height = ASPECTS[aspect_label]

    smin, smax, sdef = steps_range(model_id)
    gprofile = guidance_for(model_id)
    with st.expander("Advanced"):
        a1, a2, a3 = st.columns(3)
        if smin == smax:
            steps = smax
            a1.caption(f"Steps fixed at {smax} for this model.")
        else:
            steps = a1.slider("Steps", smin, smax, sdef, key="img_steps",
                              help="FLUX.1 schnell: 4. SDXL Lightning: 4. SDXL/SD 1.5 on Colab: 20-30.")
        guidance = a2.slider("Guidance", 0.0, 15.0, gprofile[2] if gprofile else 0.0, 0.1, key="img_guidance",
                             disabled=gprofile is None, help="Ignored by FLUX models; 5-7 for SDXL/SD 1.5.")
        seed = seed_control("img")
        if supports_negative(model_id):
            negative = st.text_input("Negative prompt", value=NEGATIVE_HINT, key="img_negative")
        else:
            negative = ""
            st.caption("This model does not take negative prompts (SDXL Lightning and the Colab SD models do).")
        if st.button("Reset to model defaults", key="img_reset"):
            st.session_state.img_steps = sdef
            st.rerun()

    if st.button("Generate images", type="primary", disabled=not configured, key="img_generate"):
        final_prompt = build_image_prompt(st.session_state.img_prompt, style)
        if not final_prompt:
            st.error("Describe the image first.")
        else:
            results = run_image_generation(
                n_images, prompt=final_prompt, model=model_id, negative_prompt=negative or None,
                width=width, height=height, steps=steps, guidance=guidance, seed=seed or None,
            )
            if results:
                st.session_state.img_results = results
                st.session_state.img_last_prompt = final_prompt
                remember(results, "image", final_prompt)
    if st.session_state.img_results:
        st.divider()
        st.caption(f"{len(st.session_state.img_results)} image(s) via {st.session_state.engine_kind}. "
                   f"Prompt: {st.session_state.get('img_last_prompt', '')[:200]}")
        render_results(st.session_state.img_results, "img", "ai-studio-images")
        if st.button("Clear results", key="img_clear"):
            st.session_state.img_results = []
            st.rerun()

# ---- Logo -------------------------------------------------------------------
with tab_logo:
    st.subheader("Logo maker")
    st.caption("Describe the brand; the app writes a logo prompt and generates it. Diffusion models output bitmaps, "
               "not vector files - treat the result as a concept to redraw or vectorise in a design tool.")
    model_id_logo = model_picker("logo")
    model_notes(model_id_logo)
    lc, rc = st.columns(2)
    with lc:
        brand = st.text_input("Brand name", key="logo_brand", placeholder="Nova Coffee")
        tagline = st.text_input("Tagline (optional)", key="logo_tagline")
        industry = st.selectbox("Industry", list(INDUSTRIES), key="logo_industry")
        include_text = st.toggle("Include the brand name in the logo", value=False, key="logo_text",
                                 help="Diffusion models often misspell text. Keep it off for a clean icon and add typography yourself.")
    with rc:
        logo_style = st.selectbox("Logo style", list(LOGO_STYLES), key="logo_style")
        colors = st.multiselect("Colours (up to 2)", list(COLOR_PALETTES), default=["Black & white"],
                                max_selections=2, key="logo_colors")
        shape = st.selectbox("Shape", list(SHAPES), key="logo_shape")
        background = st.selectbox("Background", list(BACKGROUNDS), key="logo_bg")
    c_l1, c_l2 = st.columns([1, 3])
    with c_l1:
        n_logos = st.selectbox("Variants", [1, 2, 3, 4], key="logo_n", index=1)
    with c_l2:
        remove_bg = st.toggle("Make background transparent (PNG with alpha)", value=True, key="logo_remove_bg",
                              help="Removes a plain white background by flood fill. Works best with flat logos on white.")
    prompt = build_logo_prompt(brand, industry, logo_style, colors, shape, background, include_text, tagline)
    with st.expander("Prompt (editable)", expanded=True):
        edit = st.toggle("Edit the prompt before generating", key="logo_edit")
        if edit:
            if st.session_state.get("logo_prompt_source") != prompt:
                st.session_state.logo_prompt_source = prompt
                st.session_state.logo_prompt_text = prompt
            prompt = st.text_area("Prompt", key="logo_prompt_text", height=120)
        else:
            st.code(prompt)
    lmin, lmax, ldef = steps_range(model_id_logo)
    if st.button("Generate logo variants", type="primary", disabled=not configured, key="logo_generate"):
        if not brand:
            st.error("Give the brand a name first.")
        else:
            results = run_image_generation(
                n_logos, prompt=prompt, model=model_id_logo,
                negative_prompt=NEGATIVE_LOGO if supports_negative(model_id_logo) else None,
                width=1024, height=1024, steps=ldef, guidance=guidance_for(model_id_logo)[2] if guidance_for(model_id_logo) else None,
                seed=None,
            )
            if results:
                st.session_state.logo_results = results
                remember(results, "logo", prompt)
    if st.session_state.logo_results:
        st.divider()
        st.caption(f"{len(st.session_state.logo_results)} logo variant(s) via {st.session_state.engine_kind}. "
                   f"Prompt: {st.session_state.get('logo_prompt_text', prompt)[:200]}")
        render_results(st.session_state.logo_results, "logo", "ai-studio-logos",
                       transparent=remove_bg, reuse_seed=False)
        if st.button("Clear results", key="logo_clear"):
            st.session_state.logo_results = []
            st.rerun()

# ---- Website mockup -----------------------------------------------------------
with tab_site:
    st.subheader("Website mockup")
    st.caption("Turn a one-line product idea into a landing-page mockup (hero section) you can show or iterate on.")
    model_id_site = model_picker("site")
    model_notes(model_id_site)
    wc1, wc2 = st.columns(2)
    product = wc1.text_input("Product / site name", key="site_product", placeholder="Lumen Analytics")
    description = wc2.text_input("What is it, in one line", key="site_desc",
                                  placeholder="Dashboards that explain churn in plain English")
    vibe = st.selectbox("Look and feel", list(VIBES), key="site_vibe")
    sc1, sc2, sc3 = st.columns(3)
    include_ui = sc1.toggle("UI mockup (not just an illustration)", value=True, key="site_ui")
    site_free_size = configurable_size(model_id_site)
    aspect_site = sc2.selectbox("Aspect ratio", [list(ASPECTS)[0], list(ASPECTS)[3], list(ASPECTS)[4], list(ASPECTS)[5]],
                                 key="site_aspect", index=1, disabled=not site_free_size,
                                 help="FLUX.1 schnell always returns 1024x1024.")
    n_sites = sc3.selectbox("Variants", [1, 2, 3, 4], key="site_n")
    if not site_free_size:
        st.caption("This model always returns 1024x1024; the aspect ratio box is ignored.")
    site_prompt = build_website_prompt(product, description, vibe, include_ui)
    with st.expander("Prompt (editable)"):
        edit_site = st.toggle("Edit the prompt before generating", key="site_edit")
        if edit_site:
            if st.session_state.get("site_prompt_source") != site_prompt:
                st.session_state.site_prompt_source = site_prompt
                st.session_state.site_prompt_text = site_prompt
            site_prompt = st.text_area("Prompt", key="site_prompt_text", height=110)
        else:
            st.code(site_prompt)
    if st.button("Generate mockup", type="primary", disabled=not configured, key="site_generate"):
        if not product and not description:
            st.error("Give the product a name or a one-line description.")
        else:
            w, h = ASPECTS[aspect_site] if site_free_size else (1024, 1024)
            gsite = guidance_for(model_id_site)
            results = run_image_generation(
                n_sites, prompt=site_prompt, model=model_id_site,
                negative_prompt=NEGATIVE_HINT if supports_negative(model_id_site) else None,
                width=w, height=h, steps=steps_range(model_id_site)[2], guidance=gsite[2] if gsite else None, seed=None,
            )
            if results:
                st.session_state.site_results = results
                remember(results, "website", site_prompt)
    if st.session_state.site_results:
        st.divider()
        st.caption(f"{len(st.session_state.site_results)} mockup(s) via {st.session_state.engine_kind}. "
                   f"Prompt: {st.session_state.get('site_prompt_text', site_prompt)[:200]}")
        render_results(st.session_state.site_results, "site", "ai-studio-websites", reuse_seed=False)
        if st.button("Clear results", key="site_clear"):
            st.session_state.site_results = []
            st.rerun()

# ---- Setup & FAQ -------------------------------------------------------------
with tab_help:
    st.subheader("Setup & FAQ")
    st.markdown(
        f"""
**1. Cloudflare Workers AI - the free hosted engine.** Every Cloudflare account gets
**{FREE_NEURONS_PER_DAY:,} Neurons per day** free, no card needed; the counter resets daily and anything beyond is billed
per Neuron. Setup takes two minutes:

* *Account ID*: sign in at dash.cloudflare.com; the 32-character **Account ID** sits in the right column of the home page
  (under the account name). Paste it in the sidebar.
* *API token*: dash.cloudflare.com/profile/api-tokens -> **Create Token** -> *Custom token*. Under **Account** add the
  permission **Workers AI -> Read** and select your account under *Account Resources*; continue to summary and create.
  If calls fail with 403, give it Workers AI -> Edit instead.
* Costs per image, from Cloudflare's pricing page: FLUX.1 schnell is `19.2 + steps x 38.4` Neurons, i.e. 172.8 at the
  default 4 steps (**about 57 images a day free**); FLUX.2 klein 4B is 104.2 Neurons per megapixel (**about 96 a day** at
  1024x1024); FLUX.2 dev is 18.75 per 512px input tile and 37.5 per output tile per step, so a 1024x1024 image at
  20 steps is about 3,000 Neurons (**3 a day**) - use fewer steps. SDXL Lightning and Lucid Origin are billed per tile
  and step; see the pricing page. Your live usage is at dash.cloudflare.com -> AI -> Workers AI.

| | Cloudflare Workers AI | Google Colab |
|---|---|---|
| Price | Free up to 10,000 Neurons/day, then pay per Neuron | Free T4 GPU, personal use |
| Per day | ~57 (schnell) to ~96 (klein 4B) images | As many as the session allows (~15-25 s per SDXL image) |
| Setup | Account ID + API token once | Open a notebook, run three cells, paste the link |
| Session | Always on | Link dies when Colab disconnects (idle / hours) |
| Models | FLUX.1 schnell, FLUX.2 klein 4B, SDXL Lightning, Lucid Origin, FLUX.2 dev | SDXL, SD 1.5, FLUX.1 schnell (quantised) - set in the notebook |
| Negative prompts | SDXL Lightning only | SDXL and SD 1.5 |

**2. Google Colab - your own free GPU.** The notebook `colab/colab_gpu_server.ipynb` loads a model with
`diffusers` on the free T4 GPU and starts a Gradio server with `share=True`, which prints a public
`https://....gradio.live` address - the same mechanism Gradio demos on Colab have always used. The Streamlit app calls
that address with `gradio_client`. Google does not provide an API that starts a Colab session, so the one manual step
is opening and running the notebook while signed in to your Google account (Runtime > Change runtime type > T4 GPU).
The public link is valid while the Colab session lives; free sessions disconnect after idle time or after a few
hours, so re-run the launch cell and paste the new link. Each Colab user runs their own notebook, so this engine
scales with the users rather than with one shared token.

**3. Why no GPU is needed where this app runs.** Streamlit only sends prompts and shows results. The model runs on
Cloudflare's or on the Colab VM's GPU, so this app fits Streamlit Community Cloud's free CPU tier.

**4. Logos.** Diffusion models paint bitmaps, not SVGs. Use the result as a concept, then redraw it in a vector editor
(Inkscape, Figma, Illustrator) or trace it (potrace) for the final file. Keep the brand name out of the prompt if the
spelling matters. The transparent-PNG option flood-fills the white background and softens the fringe; it works best
with flat logos on white.

**5. Video.** Workers AI has no text-to-video model, and a free Colab T4 is too small for current video models, so
video is not part of this app. For clips, use a paid provider (fal, Replicate, Modal) or your own GPU.

**6. Deploy.** Push `app.py`, `engines.py`, `prompts.py`, `utils.py`, `requirements.txt`, `colab/` and `.streamlit/` to a
public GitHub repo, then *New app* on https://share.streamlit.io. Add `CF_ACCOUNT_ID` and `CF_API_TOKEN` under
*Settings -> Secrets*. Optionally set `COLAB_NOTEBOOK_URL` (a GitHub copy of the notebook) to show an *Open in Colab*
button. Every visitor can paste their own Colab link; Colab sessions are theirs.
"""
    )
    st.markdown("**The two calls this app makes**")
    st.code(
        "# Cloudflare Workers AI (Neurons billing, free daily allowance)\n"
        "import requests\n"
        "url = f'https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell'\n"
        "r = requests.post(url, headers={'Authorization': f'Bearer {API_TOKEN}'}, json={'prompt': 'a red apple', 'steps': 4, 'seed': 7})\n"
        "import base64, io; from PIL import Image; image = Image.open(io.BytesIO(base64.b64decode(r.json()['result']['image'])))\n\n"
        "# Google Colab notebook server (free T4 GPU)\n"
        "from gradio_client import Client\n"
        "colab = Client('https://xxxx.gradio.live')\n"
        "path, seed = colab.predict('a red apple', '', 1024, 1024, 25, 6.0, 7, api_name='/generate')\n",
        language="python",
    )

# ---- History ------------------------------------------------------------------
if st.session_state.history:
    st.divider()
    st.subheader("Recent generations")
    cols = st.columns(min(6, len(st.session_state.history)))
    for i, item in enumerate(st.session_state.history[:6]):
        with cols[i]:
            try:
                st.image(thumbnail(Image.open(item["path"])), use_container_width=True)
            except Exception:  # noqa: BLE001
                st.caption("preview unavailable")
            st.caption(f"{item['kind']} - {item['when']} - {Path(item['model']).name[:18]}")
            st.caption(item["prompt"][:70] + ("..." if len(item["prompt"]) > 70 else ""))
            with open(item["path"], "rb") as fh:
                st.download_button("PNG", fh.read(), Path(item["path"]).name, "image/png", key=f"hist_{item['uid']}")
    if st.button("Clear history", key="hist_clear"):
        st.session_state.history = []
        st.rerun()
