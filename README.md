# AI Studio

Generate **images, logos and website mockups** from a Streamlit app using **free GPU inference** - no GPU on the server that runs the app.

Two engines, switched in the sidebar:

| Engine | What it is | Free allowance |
|---|---|---|
| **Cloudflare Workers AI** | Hosted REST API (`api.cloudflare.com`) serving FLUX and SDXL models | 10,000 Neurons per day (about 57-96 images), no card needed |
| **Google Colab** | Your own free T4 GPU, started from the companion notebook `colab/colab_gpu_server.ipynb` | Free while the Colab session runs (15-25 s per SDXL image) |

No hosted inference API from Hugging Face is used. The Colab notebook downloads open-model *weights* with `diffusers` (a plain file download from the Hugging Face Hub) and runs them locally on the Colab GPU.

![Image tab](docs/image-tab.jpg)

## Features

- **Image** tab: style presets (photo, cinematic, 3D, anime, pixel art...), aspect ratios, steps, guidance, seed, negative prompts where the model supports them, 1-4 images per batch, PNG / 2x / ZIP downloads.
- **Logo maker**: brand, industry, style, colours, shape and background become a logo prompt; several variants; one-click **transparent PNG** (white background removed).
- **Website mockup**: product name plus one line of copy becomes a landing-page hero mockup.
- **Cloudflare credentials check** with the list of image models visible to your account.
- **Colab engine**: download the notebook, run three cells, paste the `gradio.live` link, generate.
- Plain-language error messages for every failure mode (bad token, missing permission, exhausted allowance, dead Colab link, GPU out of memory...).
- Session history with re-downloads; generated files are kept in `outputs/`.

![Logo tab](docs/logo-tab.jpg)

## How it works

```mermaid
flowchart LR
    U[Browser] -->|Streamlit WebSocket| S[app.py - Streamlit UI]
    S --> E[engines.py]
    E -->|HTTPS REST, Neurons billing| C[Cloudflare Workers AI\nFLUX.1 schnell, FLUX.2 klein 4B, SDXL Lightning...]
    E -->|gradio_client| G[Gradio server\nin the Colab notebook]
    subgraph COLAB[Google Colab - free T4 GPU]
        G --> D[diffusers pipeline\nSDXL / SD 1.5 / FLUX.1 schnell 4-bit]
    end
    C -->|base64 image| S
    D -->|PIL image| G
```

The Streamlit app only sends prompts and shows results, so it runs comfortably on Streamlit Community Cloud's free CPU tier. Every model is billed or limited on the engine side:

- Cloudflare: Neurons per request, free daily allowance per account.
- Colab: your free runtime; the public link lives as long as the session.

## Quick start (local)

```bash
git clone https://github.com/<you>/ai-studio.git
cd ai-studio
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py            # http://localhost:3000 (override: --server.port 8501)
```

Then pick an engine in the sidebar and configure it below. Credentials typed in the sidebar stay in the browser session only; for a deployed app use environment variables or Streamlit secrets:

| Variable | Purpose |
|---|---|
| `CF_ACCOUNT_ID` | Cloudflare account (32 hex characters) |
| `CF_API_TOKEN` | Token with *Account -> Workers AI -> Read* |
| `COLAB_NOTEBOOK_URL` | Optional: a GitHub-hosted copy of the notebook, shown as an *Open in Colab* button |

## Engine 1: Cloudflare Workers AI

1. Sign in at [dash.cloudflare.com](https://dash.cloudflare.com); the **Account ID** is in the right column of the home page.
2. *My Profile -> API Tokens -> Create Token -> Custom token*: add **Account -> Workers AI -> Read**, select your account under *Account Resources*, create and copy the token.
3. Paste both in the sidebar. The app calls `GET /user/tokens/verify` and `GET /accounts/{id}/ai/models/search` to confirm access and show the available image models.

Models wired into the app (schemas from the Cloudflare documentation, December 2026):

| Model | Sizes | Steps | Guidance | Negative prompt | Cost per image | Free images/day |
|---|---|---|---|---|---|---|
| `@cf/black-forest-labs/flux-1-schnell` | fixed 1024x1024 | 1-8 (default 4) | - | no | 19.2 + steps x 38.4 = 172.8 Neurons | ~57 |
| `@cf/black-forest-labs/flux-2-klein-4b` | 256-1920, step 64 | fixed 4 | 1-10 | no | 104.2 Neurons per megapixel | ~96 at 1 MP |
| `@cf/bytedance/stable-diffusion-xl-lightning` | 256-2048, step 64 | 1-20 (default 4) | 1-30 (7.5) | yes | per tile and step, see pricing page | - |
| `@cf/leonardo/lucid-origin` | 256-2500, step 64 | 1-40 (default 4) | 0-10 (4.5) | no | partner model, see pricing page | - |
| `@cf/black-forest-labs/flux-2-dev` | 256-2048, step 64 | 1-50 (default 8 here) | - | no | 18.75 per 512px input tile/step + 37.5 per output tile/step | ~3 at 20 steps |

Any other `@cf/...` model id can be typed under *Custom model id*; the app sends `prompt`, `steps`, `seed` and, where the model accepts them, `width`, `height`, `guidance` and `negative_prompt` (JSON for schnell-style models, multipart form for klein/dev). Workers AI allows 720 text-to-image requests per minute. Live usage: dash.cloudflare.com -> AI -> Workers AI.

Licences: FLUX.1 schnell and FLUX.2 klein are Apache-2.0 (check the Terms link on each model page); FLUX.2 dev is non-commercial; SDXL Lightning and Lucid Origin carry their own terms.

## Engine 2: Google Colab (your free GPU)

Google does not offer an API that starts a Colab session, so the one manual step is opening a notebook while signed in to a Google account. The notebook then exposes a public Gradio link that the app calls.

1. In the app sidebar choose *Google Colab (your free GPU)* and click **Download the Colab notebook** (`colab/colab_gpu_server.ipynb`).
2. In [Google Colab](https://colab.research.google.com): *File -> Upload notebook*, pick the file. Set *Runtime -> Change runtime type -> T4 GPU* (free).
3. Run the three cells. The first installs `gradio` and `diffusers`, the second loads the model, the third starts the server and prints `PUBLIC_URL: https://....gradio.live`.
4. Paste that URL in the sidebar and press **Connect**. Generation now runs on the Colab GPU.

| Notebook `MODEL` | Quality | Speed on a free T4 | Negative prompts | VRAM |
|---|---|---|---|---|
| `sdxl` (default) | good | about 15-25 s per 1024px image | yes | about 7 GB |
| `sd15` | lower, 512px native | about 5-10 s | yes | about 3 GB |
| `flux-schnell` (4-bit) | high | about 1-2 min per image | ignored, 4 steps | about 10 GB |

The link is valid while the Colab session lives. Free sessions are disconnected after idle time or after a few hours; then run the last cell again and paste the new link. Each user runs their own notebook, so this engine scales with users instead of sharing one token. The server is for personal use; do not resell Colab compute.

To host the notebook on GitHub and get an *Open in Colab* button, point `COLAB_NOTEBOOK_URL` at a URL such as
`https://colab.research.google.com/github/<owner>/<repo>/blob/main/colab/colab_gpu_server.ipynb`.

## Project structure

```
ai-studio/
|-- app.py                          # Streamlit UI (sidebar engines, Image / Logo / Website tabs, FAQ)
|-- engines.py                      # CloudflareEngine + ColabEngine, model catalogue, error translation
|-- prompts.py                      # style presets, aspect ratios, logo and website prompt builders
|-- utils.py                        # PNG encoding, white-background removal, upscaling, zip
|-- colab/
|   `-- colab_gpu_server.ipynb      # free-GPU Gradio server for the Colab engine
|-- .streamlit/
|   `-- config.toml                 # port 3000, headless, theme
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Deploy on Streamlit Community Cloud

1. Push the folder to a public GitHub repository (no `outputs/`, `.logs/` or secrets - they are git-ignored).
2. [share.streamlit.io](https://share.streamlit.io) -> *New app* -> point it at the repo, main file `app.py`.
3. *Settings -> Secrets*: add `CF_ACCOUNT_ID` and `CF_API_TOKEN` (and optionally `COLAB_NOTEBOOK_URL`).

Visitors can always paste their own Colab link; sessions are per visitor.

## API snippets

```python
# Cloudflare Workers AI (Neurons billing, free daily allowance)
import base64, io, requests
from PIL import Image

url = "https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
r = requests.post(url, headers={"Authorization": "Bearer " + API_TOKEN},
                  json={"prompt": "a red apple", "steps": 4, "seed": 7})
image = Image.open(io.BytesIO(base64.b64decode(r.json()["result"]["image"])))

# Google Colab notebook server (free T4 GPU)
from gradio_client import Client
colab = Client("https://xxxx.gradio.live")
path, seed = colab.predict("a red apple", "", 1024, 1024, 25, 6.0, 7, api_name="/generate")
```

## Known limits

- **Video** is not included: Workers AI has no text-to-video model and a free T4 is too small for current video models.
- **Logos** are bitmaps, not vectors: use them as concepts and redraw or trace (`potrace`) for the final file. Keep the brand name out of the prompt if spelling matters.
- FLUX.1 schnell always returns 1024x1024 on Cloudflare; use klein 4B, SDXL Lightning or Lucid Origin for other sizes.
- The Colab link changes with every Colab run.

## Licence

Add a `LICENSE` file that matches your plans (MIT is common for this kind of project). Generated images are subject to each model's licence (see the table above).

Built with [Streamlit](https://streamlit.io), [Gradio](https://www.gradio.app), [diffusers](https://huggingface.co/docs/diffusers), [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) and [Google Colab](https://colab.research.google.com). Models by Black Forest Labs, Stability AI, ByteDance and Leonardo.AI.
