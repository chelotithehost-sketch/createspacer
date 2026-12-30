"""Prompt construction helpers: style presets, aspect ratios, logo and website-mockup builders."""
from __future__ import annotations

import re

# --------------------------------------------------------------------------
# Free-form image generation
# --------------------------------------------------------------------------

STYLE_PRESETS: dict[str, str] = {
    "None (use my prompt as is)": "",
    "Photorealistic": "photorealistic photograph, natural lighting, sharp focus, high detail, 50mm lens",
    "Cinematic": "cinematic film still, dramatic lighting, shallow depth of field, anamorphic look",
    "3D render": "clean 3D render, soft studio lighting, subsurface detail, octane style",
    "Flat illustration": "modern flat vector illustration, bold shapes, limited palette, clean edges",
    "Anime / manga": "anime illustration, clean line art, vibrant colours, detailed background",
    "Watercolour": "hand-painted watercolour, soft washes, textured paper, light grain",
    "Pixel art": "retro pixel art, 16-bit style, crisp pixels, limited palette",
    "Isometric": "isometric 3D illustration, clean geometry, soft shadows, pastel palette",
    "Line art / sketch": "minimal line art drawing, black ink on white, elegant strokes",
    "Abstract / gradient": "abstract flowing gradient shapes, smooth colour transitions, modern",
}

ASPECTS: dict[str, tuple[int, int]] = {
    "Square 1:1 (1024 x 1024)": (1024, 1024),
    "Portrait 9:16 (768 x 1344)": (768, 1344),
    "Portrait 4:5 (896 x 1120)": (896, 1120),
    "Landscape 16:9 (1344 x 768)": (1344, 768),
    "Landscape 3:2 (1216 x 832)": (1216, 832),
    "Wide 21:9 (1536 x 672)": (1536, 672),
    "Custom size": (1024, 1024),
}

EXAMPLE_PROMPTS: dict[str, str] = {
    "Product photo": "A matte ceramic coffee cup on a wooden table beside a linen napkin, warm morning light through a window",
    "Fantasy landscape": "A floating island with a lighthouse at golden hour, clouds below, painterly fantasy art",
    "Portrait": "Studio portrait of an elderly fisherman with weathered skin, soft window light, muted tones",
    "Food photography": "Overhead shot of ramen in a dark bowl with chopsticks, steam, moody light",
    "Animal character": "A corgi wearing tiny sunglasses, sitting on a beach towel, bright summer day, ultra detailed",
}

NEGATIVE_HINT = "blurry, low quality, watermark, text, extra fingers, distorted"


def build_image_prompt(prompt: str, style_preset: str) -> str:
    prompt = (prompt or "").strip().rstrip(",.")
    style = STYLE_PRESETS.get(style_preset, "")
    return f"{prompt}, {style}" if style else prompt


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s[:max_len].strip("-") or "image")


# --------------------------------------------------------------------------
# Logo builder
# --------------------------------------------------------------------------

INDUSTRIES: dict[str, str] = {
    "Technology / SaaS": "technology startup",
    "Coffee shop / cafe": "specialty coffee shop",
    "Restaurant / food": "restaurant",
    "Fitness / gym": "fitness studio",
    "Fashion / clothing": "fashion brand",
    "Beauty / skincare": "skincare brand",
    "Health / wellness": "wellness practice",
    "Finance / fintech": "fintech company",
    "Education / school": "education company",
    "Gaming / esports": "gaming studio",
    "Real estate": "real estate agency",
    "E-commerce / retail": "online store",
    "Photography": "photography studio",
    "Music / events": "music label",
    "Eco / nature": "sustainable brand",
    "Travel / tourism": "travel agency",
    "Kids / toys": "children's brand",
    "Pets": "pet care brand",
    "Legal / consulting": "consulting firm",
    "Architecture / interior": "architecture studio",
}

LOGO_STYLES: dict[str, str] = {
    "Minimalist flat": "minimalist flat vector logo",
    "Geometric": "geometric logo built from precise shapes",
    "Monogram / lettermark": "monogram lettermark logo",
    "Mascot": "friendly mascot logo",
    "Emblem / badge": "emblem badge logo with a circular seal",
    "Line art": "continuous single-line logo",
    "Gradient modern": "modern gradient logo with smooth colour blends",
    "Hand-drawn": "hand-drawn organic logo with textured strokes",
}

COLOR_PALETTES: dict[str, str] = {
    "Black & white": "black and white",
    "Navy & gold": "deep navy blue and muted gold",
    "Emerald & cream": "emerald green and cream",
    "Terracotta & sand": "terracotta orange and sand beige",
    "Coral & teal": "coral pink and teal",
    "Purple gradient": "violet to lavender gradient",
    "Forest green": "forest green with dark accents",
    "Monochrome red": "bold red on white",
    "Pastel mix": "soft pastel colours",
    "Royal blue": "royal blue with white",
}

SHAPES: dict[str, str] = {
    "None / free-form symbol": "",
    "Circle": "enclosed in a circle",
    "Hexagon": "inside a hexagon",
    "Shield": "inside a shield shape",
    "Rounded square (app icon)": "inside a rounded square app-icon shape",
}

BACKGROUNDS: dict[str, str] = {
    "White": "on a plain pure white background",
    "Light cream": "on a warm off-white cream background",
    "Dark charcoal": "on a dark charcoal background with light artwork",
    "Soft pastel": "on a soft pastel background",
}

QUALITY_SUFFIX = (
    "crisp clean edges, high contrast, centred composition with generous negative space, "
    "professional brand identity design, simple memorable shapes, flat vector style, scalable icon, "
    "no photorealism, no mockup, no watermark"
)

NEGATIVE_LOGO = "photo, realistic, 3d, blurry, complex background, tiny details, watermark"


def initials_of(brand: str) -> str:
    words = re.findall(r"[A-Za-z0-9]", brand or "")
    parts = [w for w in re.split(r"\s+", (brand or "").strip()) if w]
    if len(parts) >= 2:
        return "".join(p[0] for p in parts[:2]).upper()
    return "".join(words[:2]).upper()


def build_logo_prompt(
    brand: str,
    industry: str,
    style: str,
    colors: list[str],
    shape: str,
    background: str,
    include_text: bool,
    tagline: str = "",
) -> str:
    subject = f"{INDUSTRIES.get(industry, 'company')} called '{brand}'" if brand else INDUSTRIES.get(industry, "company")
    parts: list[str] = [f"{LOGO_STYLES.get(style, 'minimalist logo')} for a {subject}"]
    if style == "Monogram / lettermark" and brand:
        parts[0] += f", formed from the letters '{initials_of(brand)}'"
    if colors:
        parts.append(f"colour palette: {' and '.join(COLOR_PALETTES.get(c, c) for c in colors)}")
    if shape:
        parts.append(SHAPES[shape])
    parts.append("logo design, brand mark")
    parts.append(BACKGROUNDS.get(background, BACKGROUNDS["White"]))
    if include_text and brand:
        parts.append(f"with the name '{brand}' set in a clean geometric sans-serif wordmark")
        if tagline:
            parts.append(f"and the small tagline '{tagline}' underneath")
    else:
        parts.append("icon only, no text, no letters")
    parts.append(QUALITY_SUFFIX)
    return ", ".join(p for p in parts if p)


# --------------------------------------------------------------------------
# Website mockup builder
# --------------------------------------------------------------------------

VIBES: dict[str, str] = {
    "Modern SaaS": "modern SaaS product website, clean white background, bold headline, soft shadows",
    "Playful consumer": "playful consumer app website, rounded shapes, bright accent colour, fun illustrations",
    "Luxury / premium": "luxury brand website, generous white space, serif typography, muted palette",
    "Dark tech": "dark themed tech website, neon accents, glassmorphism cards",
    "Editorial / magazine": "editorial magazine style website, large serif headline, strong grid, large photo",
    "Minimal portfolio": "minimal portfolio website, lots of white space, thin lines, small type",
}


def build_website_prompt(product: str, description: str, vibe: str, include_ui: bool) -> str:
    name = f"for '{product}'" if product else "for a new product"
    what = f", {description.strip().rstrip('.')}" if description else ""
    base = f"high-fidelity UI design mockup of the hero section of a landing page {name}{what}"
    if include_ui:
        return f"{base}, {VIBES.get(vibe, VIBES['Modern SaaS'])}, navigation bar, headline, call-to-action button, product screenshot area, flat screenshot, no browser frame, no device mockup"
    return f"{base}, {VIBES.get(vibe, VIBES['Modern SaaS'])}, hero illustration only, no text"
