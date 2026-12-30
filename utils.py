"""Image utilities: PNG encoding, white-background removal for logos, upscaling, zips."""
from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s[:max_len].strip("-") or "image")


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def save_png(img: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True)
    return path


def upscale(img: Image.Image, factor: int = 2) -> Image.Image:
    """Cosmetic Lanczos upscale (keeps RGBA). Real super-resolution needs a separate model."""
    if factor <= 1:
        return img.copy()
    w, h = img.size
    return img.resize((w * factor, h * factor), Image.LANCZOS)


def thumbnail(img: Image.Image, size: int = 320) -> Image.Image:
    t = img.copy()
    t.thumbnail((size, size))
    return t


def make_transparent(img: Image.Image, tolerance: int = 40, feather: bool = True) -> Image.Image:
    """Remove a plain white (or near-white) background around a logo.

    Flood-fills from the four borders through pixels whose channels are all >= 255 - tolerance,
    then softens the anti-aliased fringe so the edge does not keep a white halo.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb).astype(np.int16)
    near_white = (arr.min(axis=2) >= 255 - tolerance)
    h, w = near_white.shape

    # Flood fill from the border through near-white pixels only (iterative, no recursion limit).
    transparent = np.zeros((h, w), dtype=bool)
    stack = []
    for x in range(w):
        for y in (0, h - 1):
            if near_white[y, x] and not transparent[y, x]:
                transparent[y, x] = True
                stack.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if near_white[y, x] and not transparent[y, x]:
                transparent[y, x] = True
                stack.append((y, x))
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and near_white[ny, nx] and not transparent[ny, nx]:
                transparent[ny, nx] = True
                stack.append((ny, nx))

    alpha = np.full((h, w), 255, dtype=np.uint8)
    alpha[transparent] = 0

    if feather:
        # Dilate the transparent mask by 2 px and give those rim pixels a partial alpha
        # proportional to how dark they are, which eats the light anti-aliased fringe.
        mask = Image.fromarray((transparent * 255).astype(np.uint8), "L").filter(ImageFilter.MaxFilter(5))
        rim = (np.asarray(mask) > 0) & (~transparent)
        minc = arr.min(axis=2)
        rim_alpha = np.clip((255 - minc) * 255.0 / max(tolerance, 1), 0, 255).astype(np.uint8)
        alpha[rim] = np.minimum(alpha[rim], rim_alpha[rim])

    out = np.dstack([np.asarray(rgb), alpha])
    return Image.fromarray(out, "RGBA")


def with_transparency_check(img: Image.Image) -> tuple[Image.Image, float]:
    """Return (rgba, fraction of transparent pixels) so the UI can report if removal did nothing."""
    rgba = make_transparent(img)
    arr = np.asarray(rgba)
    frac = float((arr[..., 3] == 0).mean())
    return rgba, frac


def zip_files(paths: list[str | Path]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            p = Path(p)
            if p.exists():
                zf.write(p, arcname=p.name)
    return buf.getvalue()


def human_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024 or unit == "GB":
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} GB"
