import asyncio
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import re
import string
import tempfile
import time
import traceback
import urllib.parse
import urllib.request
import uuid

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
import imageio.v2 as imageio
from jinja2 import Template
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, Field
from pypdf import PdfReader, PdfWriter
from starlette.middleware.cors import CORSMiddleware
import uvicorn


# ==============================================================================
# 1. CONFIGURATION & API SCHEMAS
# ==============================================================================
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
client = genai.Client(api_key=API_KEY)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = BASE_DIR / "outputs"
CACHE_ROOT = OUTPUT_ROOT / "animal_png_cache_hq"
OUTPUT_ROOT.mkdir(exist_ok=True)
CACHE_ROOT.mkdir(exist_ok=True)

app = FastAPI(title="Kids Activity Workbook Automation API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, dict] = {}
_CACHED_MODELS: list[str] = []
_GEMINI_IMAGE_BLOCKED = False


class DynamicBookRequest(BaseModel):
    theme: str = Field(
        default="Christmas with Jungle Animals",
        description="Any theme: Christmas with Jungle Animals, Dinosaurs, Ocean Animals, Space Safari, Farm Animals, Unicorns.",
    )
    book_title: str | None = Field(
        default="Christmas Jungle Activity Pack",
        description="Cover title (3-4 words). Leave null for AI-generated title.",
    )
    age_group: str = Field(default="3-5")
    total_pages: int = Field(default=100, ge=30, le=120)
    art_style_prompt: str = Field(
        default="Vibrant Pixar-style 2D children's book illustration, super cute smiling baby animals with big sparkling eyes, thick clean dark outlines, rich saturated colors",
    )


# ==============================================================================
# 2. GEMINI AI CLIENT & CURRICULUM PLANNER
# ==============================================================================
def _resolve_text_models() -> list[str]:
    global _CACHED_MODELS
    if not _CACHED_MODELS:
        try:
            _CACHED_MODELS = [
                m.name.replace("models/", "") for m in client.models.list()
            ]
        except Exception as e:
            print(f"Model list warning: {e}")

    preferred = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.8-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.0-flash-lite",
        "gemini-3.0-flash",
    ]
    ordered = [m for m in preferred if m in _CACHED_MODELS]
    blocked = ("2.5", "2.0", "image", "imagen", "embedding", "tts", "veo", "lyria", "aqa", "robotics")
    for name in _CACHED_MODELS:
        if "gemini" in name and not any(k in name for k in blocked) and name not in ordered:
            ordered.append(name)
    return ordered or ["gemini-3.5-flash-lite", "gemini-3.5-flash"]


def _call_gemini_json_sync(prompt: str) -> dict:
    models = _resolve_text_models()
    last_err = None
    for attempt in range(5):
        model_name = models[attempt % len(models)]
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            raw = res.text.strip()
            if raw.startswith("```"):
                raw = raw.strip("`").removeprefix("json").strip()
            return json.loads(raw)
        except Exception as e:
            last_err = e
            if any(c in str(e).upper() for c in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"]):
                time.sleep(3 * (attempt + 1))
                continue
            print(f"Model {model_name} warning: {e}")
    raise RuntimeError(f"Gemini planning failed: {last_err}")


def _generate_curriculum_blueprint_sync(req: DynamicBookRequest, cache_dir: Path) -> dict:
    bp_path = cache_dir / "blueprint.json"
    if bp_path.exists():
        try:
            cached = json.loads(bp_path.read_text(encoding="utf-8"))
            if len(cached.get("alphabets", [])) >= 26 and len(cached.get("coloring_animals", [])) >= 18:
                return cached
        except Exception:
            pass

    prompt = f"""
    Design a 100-page preschool activity workbook curriculum for "{req.theme}" (ages {req.age_group}).
    Every single page must feature a DIFFERENT cute animal—never plants, rocks, or inanimate objects alone.

    Return strictly valid JSON with these exact keys:
    1. "book_title": Punchy 3-4 word cover title (e.g. "Christmas Jungle Activity Pack").
    2. "tagline": Short cover subtitle (max 62 chars).
    3. "palette": {{"primary": "#...", "secondary": "#...", "accent": "#...", "soft_bg": "#..."}} (rich primary/secondary readable with white text, gold accent, light pastel soft_bg).
    4. "feature_badges": Array of 3 short highlights with emojis (e.g. ["🦁 26 Jungle A–Z Pages", "🎁 Counting & Matching", "🎨 18 Coloring Pages"]).
    5. "alphabets": Array of 26 objects [{{"letter": "A", "animal": "AnimalStartingWithA"}}, ... up to Z]. Every item MUST be a real animal starting with that letter.
    6. "counting_animals": Array of 15 DIFFERENT cute animals (2-3 words each) for counting pages 1 to 15.
    7. "coloring_animals": Array of 18 DIFFERENT adorable animals in action poses (2-4 words each, max 20 chars) for full-page coloring.
    """
    blueprint = _call_gemini_json_sync(prompt)
    bp_path.write_text(json.dumps(blueprint, indent=2), encoding="utf-8")
    return blueprint


# ==============================================================================
# 3. HD ANIMAL PNG GENERATOR & NON-CACHING FALLBACK GUARD
# ==============================================================================
def _is_blank_image(img: Image.Image) -> bool:
    gray = np.array(img.convert("L"))
    if float(np.std(gray)) < 5.0:
        return True
    return float(np.mean(gray < 242)) < 0.008


def _process_image_style(img: Image.Image, mode: str) -> Image.Image:
    if mode == "coloring":
        gray = img.convert("L")
        return gray.point(lambda x: 0 if x < 172 else 255).convert("RGB")

    rgb = img.convert("RGB")
    rgb = ImageEnhance.Color(rgb).enhance(1.24)
    rgb = ImageEnhance.Contrast(rgb).enhance(1.08)
    rgb = ImageEnhance.Sharpness(rgb).enhance(1.35)

    if mode == "sticker":
        rgba = rgb.convert("RGBA")
        arr = np.array(rgba)
        white_mask = (arr[:, :, 0] > 238) & (arr[:, :, 1] > 238) & (arr[:, :, 2] > 238)
        arr[white_mask, 3] = 0
        return Image.fromarray(arr, mode="RGBA")
    return rgb


def _draw_fallback_animal(w: int, h: int, seed: int, mode: str) -> Image.Image:
    rng = random.Random(seed)
    colors = [(234, 88, 12), (22, 163, 74), (37, 99, 235), (219, 39, 119), (202, 138, 4)]
    fur = (255, 255, 255) if mode == "coloring" else rng.choice(colors)
    bg = (254, 243, 199) if mode == "cover" else (255, 255, 255)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    cx, cy = w // 2, int(h * 0.55)
    r = int(min(w, h) * 0.28)

    draw.ellipse([cx - r - 35, cy - r - 35, cx - r // 4, cy - r // 4], fill=fur, outline=(15, 23, 42), width=10)
    draw.ellipse([cx + r // 4, cy - r - 35, cx + r + 35, cy - r // 4], fill=fur, outline=(15, 23, 42), width=10)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fur, outline=(15, 23, 42), width=11)
    hat_fill = (255, 255, 255) if mode == "coloring" else (220, 38, 38)
    draw.polygon([(cx - r + 20, cy - r + 12), (cx + 12, cy - r - 135), (cx + r - 20, cy - r + 12)], fill=hat_fill, outline=(15, 23, 42), width=10)
    draw.rounded_rectangle([cx - r + 8, cy - r - 10, cx + r - 8, cy - r + 26], radius=16, fill=(255, 255, 255), outline=(15, 23, 42), width=9)
    draw.ellipse([cx - 64, cy - 28, cx - 34, cy + 4], fill=(15, 23, 42))
    draw.ellipse([cx + 34, cy - 28, cx + 64, cy + 4], fill=(15, 23, 42))
    draw.arc([cx - 58, cy + 30, cx + 58, cy + 98], start=15, end=165, fill=(15, 23, 42), width=9)
    return img


def _fetch_ai_image(prompt: str, seed: int, w: int, h: int) -> Image.Image | None:
    global _GEMINI_IMAGE_BLOCKED

    # 1. Gemini Paid Image API
    if not _GEMINI_IMAGE_BLOCKED:
        try:
            res = client.models.generate_content(
                model="gemini-3.1-flash-image",
                contents=[prompt],
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            for cand in res.candidates or []:
                for part in getattr(cand.content, "parts", []) or []:
                    if part.inline_data and part.inline_data.data:
                        img = Image.open(BytesIO(part.inline_data.data))
                        if not _is_blank_image(img):
                            return img
        except Exception as e:
            err_msg = str(e)
            print(f"Gemini image API notice: {err_msg[:180]}")
            if any(k in err_msg for k in ["limit: 0", "NOT_FOUND", "429", "RESOURCE_EXHAUSTED"]):
                _GEMINI_IMAGE_BLOCKED = True

    # 2. Optional Hugging Face FLUX backup
    if HF_TOKEN:
        try:
            req = urllib.request.Request(
                "[https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell](https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell)",
                data=json.dumps({"inputs": prompt}).encode("utf-8"),
                headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                img = Image.open(BytesIO(resp.read()))
                if not _is_blank_image(img):
                    return img
        except Exception:
            pass

    # 3. Free Pollinations FLUX backup
    encoded = urllib.parse.quote(prompt)
    for attempt in range(4):
        url = f"[https://image.pollinations.ai/prompt/](https://image.pollinations.ai/prompt/){encoded}?width={w}&height={h}&nologo=true&seed={seed + attempt * 19}&model=flux"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=55) as resp:
                raw = resp.read()
                if len(raw) > 4000:
                    img = Image.open(BytesIO(raw))
                    if not _is_blank_image(img):
                        return img
        except Exception:
            pass
        time.sleep(2.5 * (attempt + 1))
    return None


def _generate_animal_png_sync(
    prompt: str, cache_path: Path, temp_dir: Path, seed: int, mode: str
) -> Path:
    if cache_path.exists():
        try:
            existing = Image.open(cache_path)
            if cache_path.stat().st_size > 15000 and not _is_blank_image(existing):
                return cache_path
            cache_path.unlink(missing_ok=True)
        except Exception:
            cache_path.unlink(missing_ok=True)

    w, h = (1200, 800) if mode == "cover" else (1024, 1024)
    img = _fetch_ai_image(prompt, seed, w, h)

    # Save to permanent cache ONLY if a genuine AI illustration succeeded
    if img is not None and not _is_blank_image(img):
        _process_image_style(img, mode).save(cache_path, format="PNG")
        return cache_path

    # Store temporary fallback outside cache_dir so it is never permanently cached
    temp_fallback = temp_dir / f"temp_{cache_path.name}"
    _process_image_style(_draw_fallback_animal(w, h, seed, mode), mode).save(temp_fallback, format="PNG")
    return temp_fallback


# ==============================================================================
# 4. HTML TEMPLATES (100-PAGE WORKBOOK, FLAT-LAY COVER & INSIDE PREVIEW)
# ==============================================================================
WORKBOOK_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="[https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Codystar&family=Fredoka:wght@500;600;700&display=swap](https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Codystar&family=Fredoka:wght@500;600;700&display=swap)" rel="stylesheet">
<style>
  @page { size: A4; margin: 0; }
  body { margin: 0; padding: 0; font-family: 'Fredoka', sans-serif; color: #1E293B; background: #FFF; }
  .page {
    width: 210mm; height: 297mm; padding: 8mm; box-sizing: border-box;
    page-break-after: always; display: flex; flex-direction: column;
    justify-content: space-between; overflow: hidden; background: #FFF;
  }
  .page:last-child { page-break-after: auto; }
  .candy-border {
    padding: 7mm;
    background: repeating-linear-gradient(
      45deg, {{ p.primary }}, {{ p.primary }} 14px, #FFF 14px, #FFF 28px,
      {{ p.secondary }} 28px, {{ p.secondary }} 42px, #FFF 42px, #FFF 56px
    );
  }
  .inner-frame {
    width: 100%; height: 100%; border: 4.5px solid {{ p.primary }}; border-radius: 22px;
    padding: 7.5mm; box-sizing: border-box; display: flex; flex-direction: column;
    justify-content: space-between; background: {{ p.soft_bg }};
  }
  .top-banner {
    background: linear-gradient(135deg, {{ p.primary }}, {{ p.secondary }});
    color: #fff; border-radius: 14px; padding: 9px 16px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .banner-title { font-family: 'Bubblegum Sans', cursive; font-size: 21pt; }
  .banner-pill { background: #FFF; color: {{ p.primary }}; font-weight: 700; padding: 4px 14px; border-radius: 20px; font-size: 10.5pt; }
  .instruction { text-align: center; font-size: 13pt; color: #334155; font-weight: 600; }
  .trace-line {
    font-family: 'Codystar', cursive; font-size: 42pt; letter-spacing: 11px;
    text-align: center; border-bottom: 2px dashed #94A3B8; padding: 3px 0; color: #000; white-space: nowrap;
  }
  .bubble-letter {
    font-family: 'Bubblegum Sans', cursive; font-size: 86pt; line-height: 1;
    color: #FFF; -webkit-text-stroke: 4px {{ p.primary }}; text-shadow: 4px 4px 0px {{ p.accent }};
  }
  .card-box { border: 3px solid {{ p.secondary }}; border-radius: 16px; padding: 8px 12px; background: #FFF; text-align: center; }
  .hunt-letter {
    display: inline-block; width: 40px; height: 40px; line-height: 40px;
    border: 2.5px solid {{ p.primary }}; border-radius: 50%; margin: 0 4px; font-size: 18pt; font-weight: 700; background: #fff;
  }
  .count-stage {
    width: 100%; box-sizing: border-box; background: #FFF; border: 3.5px dashed {{ p.accent }};
    border-radius: 18px; padding: 10px; display: flex; flex-wrap: wrap; justify-content: center;
    gap: 8px; min-height: 62mm; align-items: center;
  }
  .ten-frame { width: 100%; max-width: 168mm; margin: 0 auto; display: grid; grid-template-columns: repeat(10, 1fr); gap: 5px; }
  .tf-cell { height: 13.5mm; border: 2.5px solid {{ p.secondary }}; border-radius: 6px; background: #fff; }
  .match-row { display: flex; justify-content: space-between; align-items: center; padding: 2px 12mm; }
  .match-card {
    width: 112px; height: 112px; border: 3.5px solid {{ p.primary }}; border-radius: 18px;
    padding: 6px; box-sizing: border-box; background: #fff; display: flex; align-items: center; justify-content: center;
  }
  .anchor-dot { width: 16px; height: 16px; border-radius: 50%; background: {{ p.secondary }}; }
  .pattern-row {
    width: 100%; box-sizing: border-box; display: flex; justify-content: space-around; align-items: center;
    background: #fff; border: 3px solid #CBD5E1; border-radius: 18px; padding: 8px 10px;
  }
  .mystery-box {
    width: 72px; height: 72px; border: 3.5px dashed {{ p.primary }}; border-radius: 16px;
    display: flex; align-items: center; justify-content: center; font-size: 28pt; font-weight: 700;
    color: {{ p.primary }}; background: {{ p.soft_bg }};
  }
  .odd-row { display: flex; justify-content: space-around; align-items: center; margin: 6mm 0; }
  .odd-card {
    width: 132px; height: 132px; padding: 8px; box-sizing: border-box; border: 3.5px solid {{ p.accent }};
    border-radius: 20px; background: #fff; display: flex; align-items: center; justify-content: center;
  }
  .coloring-stage { width: 166mm; height: 174mm; margin: 0 auto; background: #fff; border-radius: 14px; display: flex; align-items: center; justify-content: center; }
  .coloring-stage img { max-width: 100%; max-height: 100%; object-fit: contain; }
  .footer { text-align: center; font-size: 9.5pt; color: #64748B; font-weight: 600; }
</style>
</head>
<body>

{% for page in pages %}
  {% if page.kind == 'cover' %}
  <div class="page candy-border">
    <div style="width:100%; height:100%; border-radius: 26px; background: radial-gradient(circle at top, #FFFBEB 0%, #FFFDF9 65%, {{ p.soft_bg }} 100%); border: 5px solid {{ p.accent }}; padding: 8mm; box-sizing: border-box; display:flex; flex-direction:column; justify-content:space-between; text-align:center; position:relative;">
      <div style="position:absolute; top:11mm; left:7mm; width:34mm; height:34mm; background:#FFFDF9; color:#EA580C; border-radius:50%; border:5px solid #EA580C; box-shadow:0 8px 18px rgba(0,0,0,0.22); display:flex; flex-direction:column; justify-content:center; align-items:center; transform:rotate(-12deg); z-index:10;">
        <span style="font-size:21pt; font-weight:700; line-height:0.95;">{{ total_pages }}+</span>
        <span style="font-size:10pt; font-weight:700; line-height:1.05;">PDF<br>pages</span>
      </div>
      <div style="background:#FFFFFF; border-radius:28px; padding:12px 18px; margin: 1mm 10mm 0 18mm; border:4px solid {{ p.primary }}; box-shadow:0 10px 22px rgba(0,0,0,0.16);">
        <div style="font-size:10.5pt; font-weight:700; color:{{ p.secondary }}; letter-spacing:1.4px;">★ {{ theme.upper() }} • AGES {{ age_group }} ★</div>
        <h1 style="font-family:'Bubblegum Sans', cursive; font-size:35pt; color:{{ p.primary }}; margin: 2mm 0 0 0; line-height:1.02; text-shadow: 2px 3px 0px #FDE68A;">{{ book_title.upper() }}</h1>
      </div>
      <div style="width:176mm; height:132mm; margin: 1mm auto; border-radius:22px; overflow:hidden; border:6px solid #FFFFFF; outline: 4px solid {{ p.accent }}; box-shadow:0 14px 28px rgba(0,0,0,0.22); position:relative;">
        <img src="{{ page.cover_uri }}" style="width:100%; height:100%; object-fit:cover;">
        <div style="position:absolute; bottom:10px; left:50%; transform:translateX(-50%); background:rgba(15,23,42,0.86); color:#FACC15; padding:5px 20px; border-radius:20px; font-size:11pt; font-weight:700; white-space:nowrap;">{{ tagline }}</div>
      </div>
      <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:9px;">
        {% for badge in feature_badges %}
        <div style="background:#FFFFFF; border:2.5px solid {{ p.primary }}; border-bottom:5px solid {{ p.primary }}; border-radius:14px; padding:8px 6px; font-size:10.5pt; font-weight:700; color:#1E293B;">{{ badge }}</div>
        {% endfor %}
      </div>
      <div style="background: linear-gradient(90deg, {{ p.primary }}, {{ p.secondary }}); color:#fff; padding:10px; border-radius:16px; font-size:12.5pt; font-weight:700;">INSTANT PRINTABLE A4 PDF • PRINT UNLIMITED COPIES AT HOME</div>
    </div>
  </div>

  {% elif page.kind == 'welcome' %}
  <div class="page">
    <div class="inner-frame" style="text-align:center;">
      <div class="top-banner"><span class="banner-title">Welcome Little Explorer!</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div style="margin:auto 0;">
        <img src="{{ page.animal_uri }}" style="width:210px; height:210px; object-fit:contain; margin:0 auto 4mm auto;">
        <h2 style="font-family:'Bubblegum Sans', cursive; font-size:30pt; color:{{ p.primary }}; margin:0 0 8mm 0;">This {{ book_title }} Belongs To:</h2>
        <div style="border-bottom:4px dashed {{ p.primary }}; width:145mm; height:16mm; margin:0 auto 12mm auto;"></div>
        <div style="display:flex; justify-content:space-around; font-size:16pt; font-weight:700;"><div>My Age: __________</div><div>Favorite Animal: ______________</div></div>
      </div>
      <div class="card-box" style="font-size:12.5pt; color:{{ p.secondary }}; font-weight:700;">Parent Tip: Print extra copies of favorite animal pages anytime!</div>
    </div>
  </div>

  {% elif page.kind == 'alphabet' %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">{{ page.letter }} is for {{ page.animal }}</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div style="display:flex; justify-content:center; align-items:center; gap:26px;">
        <div class="bubble-letter">{{ page.letter }} {{ page.letter.lower() }}</div>
        <img src="{{ page.animal_uri }}" style="width:170px; height:170px; object-fit:contain;">
      </div>
      <div class="instruction">Trace the uppercase and lowercase letters:</div>
      {% for _ in range(3) %}<div class="trace-line">{{ page.letter }}{{ page.letter.lower() }} {{ page.letter }}{{ page.letter.lower() }} {{ page.letter }}{{ page.letter.lower() }}</div>{% endfor %}
      <div class="card-box">
        <div style="font-size:12.5pt; margin-bottom:6px;">Letter Hunt: Find and circle every <b>"{{ page.letter }}"</b>!</div>
        {% for h in page.hunt %}<span class="hunt-letter">{{ h }}</span>{% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

  {% elif page.kind == 'counting' %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Count {{ page.animal_label }}: Number {{ page.count_val }}</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div class="instruction">1. Point and count the <b>{{ page.animal_label }}</b> aloud:</div>
      <div class="count-stage">{% for _ in range(page.count_val) %}<img src="{{ page.animal_uri }}" style="width:{{ page.icon_px }}px; height:{{ page.icon_px }}px; object-fit:contain;">{% endfor %}</div>
      <div class="instruction">2. Color exactly <b>{{ page.count_val }}</b> boxes in the ten-frames:</div>
      <div class="ten-frame">{% for _ in range(20) %}<div class="tf-cell"></div>{% endfor %}</div>
      <div class="instruction">3. Trace the number {{ page.count_val }}:</div>
      <div class="trace-line">{{ page.count_val }}  {{ page.count_val }}  {{ page.count_val }}  {{ page.count_val }}</div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

  {% elif page.kind == 'matching' %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Animal Match-Up #{{ page.idx }}</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div class="instruction">Draw a line from each animal on the left to its matching twin on the right!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:2mm 0;">
        {% for pair in page.pairs %}
        <div class="match-row">
          <div class="match-card"><img src="{{ pair.left }}" style="width:96px; height:96px; object-fit:contain;"></div>
          <div class="anchor-dot"></div><div style="width:40mm; border-bottom:2.5px dotted #94A3B8;"></div><div class="anchor-dot"></div>
          <div class="match-card"><img src="{{ pair.right }}" style="width:96px; height:96px; object-fit:contain;"></div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

  {% elif page.kind == 'pattern' %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Animal Patterns #{{ page.idx }}</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div class="instruction">Look at each animal row and draw what comes next in the <b>?</b> box!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:2mm 0;">
        {% for seq in page.sequences %}
        <div class="pattern-row">
          {% for u in seq %}<img src="{{ u }}" style="width:76px; height:76px; object-fit:contain;">{% endfor %}
          <div class="mystery-box">?</div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

  {% elif page.kind == 'odd_one_out' %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Spot the Odd Animal Out #{{ page.idx }}</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div class="instruction">Circle the one animal in each row that is different from the rest!</div>
      {% for row in page['rows'] %}
      <div class="odd-row">{% for u in row %}<div class="odd-card"><img src="{{ u }}" style="width:112px; height:112px; object-fit:contain;"></div>{% endfor %}</div>
      {% endfor %}
      <div class="card-box" style="font-size:12.5pt;">Brain Bonus: Name all the animals you see on this page!</div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

  {% elif page.kind == 'paths' %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Scissor &amp; Pencil Paths #{{ page.idx }}</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div class="instruction">Help each animal follow the dotted trail from left to right!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:2mm 0;">
        {% for trail in page.trails %}
        <div style="display:flex; align-items:center; justify-content:space-between; padding:0 3mm;">
          <img src="{{ trail.animal_uri }}" style="width:98px; height:98px; object-fit:contain;">
          <svg width="400" height="90" viewBox="0 0 400 90">
            {% if trail.style == 0 %}<path d="M 10 45 L 105 14 L 200 76 L 295 14 L 390 45" stroke="#334155" stroke-width="5.5" stroke-dasharray="12,10" fill="none" stroke-linejoin="round"/>
            {% elif trail.style == 1 %}<path d="M 10 45 Q 105 -5, 200 45 T 390 45" stroke="#334155" stroke-width="5.5" stroke-dasharray="12,10" fill="none"/>
            {% else %}<path d="M 10 45 C 95 -12, 135 102, 200 45 S 305 -12, 390 45" stroke="#334155" stroke-width="5.5" stroke-dasharray="12,10" fill="none"/>{% endif %}
          </svg>
          <div style="width:42px; height:42px; border-radius:50%; background:{{ p.accent }}; color:#fff; display:flex; align-items:center; justify-content:center; font-size:20pt; font-weight:700;">★</div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

  {% elif page.kind == 'coloring' %}
  <div class="page">
    <div class="inner-frame" style="background:#FFFFFF;">
      <div class="top-banner"><span class="banner-title">Color &amp; Spell: {{ page.subject }}</span><span class="banner-pill">PAGE {{ loop.index }}</span></div>
      <div class="coloring-stage"><img src="{{ page.coloring_uri }}"></div>
      <div class="trace-line" style="font-size:{{ '22pt' if page.subject|length > 13 else '33pt' }}; letter-spacing:{{ '4px' if page.subject|length > 13 else '9px' }}; border-top:2px dashed #94A3B8;">{{ page.subject }}</div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

  {% elif page.kind == 'certificate' %}
  <div class="page" style="background:{{ p.soft_bg }};">
    <div class="inner-frame" style="border: 8px double {{ p.primary }}; text-align:center; background:#FFFDF9;">
      <div>
        <span style="background:{{ p.accent }}; color:#fff; padding:6px 20px; border-radius:20px; font-size:12pt; font-weight:700;">OFFICIAL AWARD</span>
        <h1 style="font-family:'Bubblegum Sans', cursive; font-size:36pt; color:{{ p.primary }}; margin:5mm 0 2mm 0;">SUPER STAR CERTIFICATE</h1>
        <p style="font-size:14.5pt; color:{{ p.secondary }}; font-weight:700; margin:0;">Certificate of Preschool Achievement</p>
      </div>
      <div>
        <img src="{{ page.animal_uri }}" style="width:155px; height:155px; object-fit:contain; margin:0 auto 4mm auto;">
        <p style="font-size:14.5pt; margin:4px 0;">This certificate is proudly awarded to</p>
        <div style="border-bottom:4px solid #1E293B; width:145mm; margin:10mm auto 5mm auto; height:10mm;"></div>
        <p style="font-size:14.5pt; line-height:1.45;">for completing all <b>{{ total_pages }} pages</b> of<br><b style="color:{{ p.primary }}; font-size:17pt;">{{ book_title }}!</b></p>
        <div style="font-size:44pt; color:{{ p.accent }}; margin:4mm 0; letter-spacing:8px;">★ ★ ★ ★ ★</div>
      </div>
      <div style="display:flex; justify-content:space-around; margin-bottom:4mm; font-size:12.5pt; font-weight:700;"><div>Date: _____________________</div><div>Parent / Teacher: _____________________</div></div>
    </div>
  </div>
  {% endif %}
{% endfor %}

</body>
</html>
"""

FLATLAY_COVER_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="[https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Fredoka:wght@600;700&display=swap](https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Fredoka:wght@600;700&display=swap)" rel="stylesheet">
<style>
  body {
    margin: 0; width: 1600px; height: 1280px;
    background: repeating-linear-gradient(90deg, #EBD5B3 0px, #E5CCA6 158px, #CFAF82 160px, #E8D0AC 162px, #E2C59B 318px, #CFAF82 320px);
    font-family: 'Fredoka', sans-serif; position: relative; overflow: hidden;
  }
  .wood-vignette { position: absolute; inset: 0; background: radial-gradient(circle at center, rgba(255,255,255,0.18) 0%, rgba(120,72,24,0.22) 100%); }
  .sheet { position: absolute; width: 390px; background: #FFF; padding: 8px; border-radius: 14px; box-shadow: 0 18px 34px rgba(45,25,8,0.34); border: 3px solid #FFF; }
  .sheet img { width: 100%; display: block; border-radius: 8px; }
  .p1 { top: -35px; left: 25px; transform: rotate(-9deg); } .p2 { top: -45px; left: 430px; transform: rotate(4deg); }
  .p3 { top: -40px; right: 390px; transform: rotate(-5deg); } .p4 { top: -30px; right: 15px; transform: rotate(8deg); }
  .p5 { bottom: -45px; left: 20px; transform: rotate(7deg); } .p6 { bottom: -55px; left: 420px; transform: rotate(-4deg); }
  .p7 { bottom: -50px; right: 400px; transform: rotate(5deg); } .p8 { bottom: -35px; right: 20px; transform: rotate(-8deg); }
  .sticker-hub {
    position: absolute; top: 50%; left: 52%; transform: translate(-50%, -50%); width: 890px;
    background: #FFF; border-radius: 48px; padding: 34px 48px; box-sizing: border-box;
    box-shadow: 0 0 0 14px #FFF, 0 26px 55px rgba(30,15,5,0.42); text-align: center; z-index: 20;
  }
  .sticker-inner { border: 5px dashed {{ p.accent }}; border-radius: 36px; padding: 22px 28px; background: #FFFDF9; }
  .title-top { font-family: 'Bubblegum Sans', cursive; font-size: 74px; color: {{ p.primary }}; line-height: 0.96; text-shadow: 0 4px 0 #FDE68A; }
  .title-bottom { font-family: 'Bubblegum Sans', cursive; font-size: 82px; color: {{ p.secondary }}; line-height: 0.98; margin-top: 6px; text-shadow: 0 4px 0 #DCFCE7; }
  .subtitle-pill { display: inline-block; margin-top: 14px; background: {{ p.accent }}; color: #FFF; font-size: 24px; font-weight: 700; padding: 8px 26px; border-radius: 30px; }
  .cutout-left { position: absolute; left: -75px; top: -35px; width: 225px; height: 225px; object-fit: contain; filter: drop-shadow(0 8px 12px rgba(0,0,0,0.28)); transform: rotate(-8deg); z-index: 25; }
  .cutout-right { position: absolute; right: -70px; bottom: -25px; width: 225px; height: 225px; object-fit: contain; filter: drop-shadow(0 8px 12px rgba(0,0,0,0.28)); transform: rotate(8deg); z-index: 25; }
  .page-seal {
    position: absolute; top: 390px; left: 165px; width: 245px; height: 245px; border-radius: 50%;
    background: #FFFDF9; border: 10px solid #FFF; box-shadow: 0 18px 36px rgba(30,15,5,0.36);
    display: flex; flex-direction: column; justify-content: center; align-items: center; transform: rotate(-14deg); z-index: 30; text-align: center;
  }
</style>
</head>
<body>
  <div class="wood-vignette"></div>
  {% for u in sheet_uris %}<div class="sheet p{{ loop.index }}"><img src="{{ u }}"></div>{% endfor %}
  <div class="page-seal">
    <div style="font-size:66px; font-weight:700; color:#EA580C; line-height:0.92;">{{ total_pages }}+</div>
    <div style="font-size:34px; font-weight:700; color:#C2410C; line-height:1.02;">PDF<br>pages</div>
  </div>
  <div class="sticker-hub">
    <img class="cutout-left" src="{{ left_animal_uri }}">
    <img class="cutout-right" src="{{ right_animal_uri }}">
    <div class="sticker-inner">
      <div class="title-top">{{ line_1.upper() }}</div>
      <div class="title-bottom">{{ line_2.upper() }}</div>
      <div class="subtitle-pill">AGES {{ age_group }} • INSTANT PRINTABLE DOWNLOAD</div>
    </div>
  </div>
</body>
</html>
"""

MOCKUP_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="[https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Fredoka:wght@600;700&display=swap](https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Fredoka:wght@600;700&display=swap)" rel="stylesheet">
<style>
  body {
    margin: 0; width: 1600px; height: 2000px;
    background: linear-gradient(145deg, {{ p.primary }} 0%, {{ p.secondary }} 100%);
    font-family: 'Fredoka', sans-serif; display: flex; flex-direction: column;
    align-items: center; justify-content: space-between; padding: 65px; box-sizing: border-box; overflow: hidden;
  }
  .headline-card { background: #FFFDF9; border: 6px dashed {{ p.accent }}; border-radius: 32px; padding: 32px 54px; text-align: center; box-shadow: 0 20px 45px rgba(0,0,0,0.3); width: 100%; box-sizing: border-box; }
  .grid-showcase { display: grid; grid-template-columns: repeat(3, 1fr); gap: 36px; width: 100%; margin: auto 0; }
  .sheet { background: #fff; padding: 12px; border-radius: 18px; box-shadow: 0 22px 40px rgba(0,0,0,0.38); }
  .sheet img { width: 100%; display: block; border-radius: 10px; }
  .s1 { transform: rotate(-3deg); } .s2 { transform: translateY(-14px); } .s3 { transform: rotate(3deg); }
  .s4 { transform: rotate(2.5deg); } .s5 { transform: translateY(10px); } .s6 { transform: rotate(-2.5deg); }
  .bottom-strip { background: {{ p.accent }}; color: #fff; font-size: 30px; font-weight: 700; padding: 22px 48px; border-radius: 50px; box-shadow: 0 12px 30px rgba(0,0,0,0.28); }
</style>
</head>
<body>
  <div class="headline-card">
    <div style="font-size:26px; font-weight:700; color:{{ p.secondary }}; letter-spacing:2px;">LOOK INSIDE • INSTANT PRINTABLE WORKBOOK</div>
    <div style="font-family:'Bubblegum Sans', cursive; font-size:62px; color:{{ p.primary }}; line-height:1.05; margin-top:8px;">{{ book_title.upper() }}</div>
  </div>
  <div class="grid-showcase">{% for u in page_uris %}<div class="sheet s{{ loop.index }}"><img src="{{ u }}"></div>{% endfor %}</div>
  <div class="bottom-strip">{{ total_pages }} PAGES • 44+ ANIMALS • TRACING • COUNTING • LOGIC &amp; COLORING</div>
</body>
</html>
"""


# ==============================================================================
# 5. SINGLE-PASS PDF, MOCKUP & PROMO VIDEO BUILDER
# ==============================================================================
def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4)) if len(h) == 6 else (30, 41, 59)


def _load_bold_font(size: int):
    for path in ["arialbd.ttf", "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _build_promo_video_sync(video_path: Path, slides: list[tuple[Path, str, str]], palette: dict, book_title: str):
    W, H, fps = 720, 1280, 24
    c_pri, c_sec, c_acc = _hex_to_rgb(palette["primary"]), _hex_to_rgb(palette["secondary"]), _hex_to_rgb(palette["accent"])

    grad = np.zeros((H, W, 3), dtype=np.uint8)
    for y in range(H):
        t = y / (H - 1)
        grad[y, :] = [int(c_pri[i] * (1 - t) + c_sec[i] * t) for i in range(3)]
    bg_img = Image.fromarray(grad, mode="RGB")

    rng = random.Random(2026)
    sparkles = [(rng.randint(30, W - 30), rng.randint(150, H - 180), rng.randint(4, 10), rng.uniform(0.6, 1.5), rng.uniform(0, 6.28)) for _ in range(28)]
    font_title, font_tag, font_cap = _load_bold_font(31), _load_bold_font(22), _load_bold_font(25)

    valid_slides = [s for s in slides if s[0].exists()]
    durations = [56 if i in (0, len(valid_slides) - 1) else 36 for i in range(len(valid_slides))]
    total_frames = sum(durations)
    global_frame = 0

    writer = imageio.get_writer(str(video_path), fps=fps, codec="libx264", pixelformat="yuv420p", quality=8)
    for idx, (img_path, top_tag, caption) in enumerate(valid_slides):
        card_src = Image.open(img_path).convert("RGB")
        f_count = durations[idx]
        direction = 1 if idx % 2 == 0 else -1

        for f_i in range(f_count):
            progress = f_i / max(1, f_count - 1)
            enter_t = 1.0 - pow(1.0 - min(1.0, f_i / 10.0), 3)
            offset_x = int((1.0 - enter_t) * 260 * direction)
            bob_y = int(math.sin(progress * math.pi * 2) * 6)

            scale = 0.93 + 0.07 * progress
            max_w = 640 if card_src.width > card_src.height else 595
            tw = int(max_w * scale)
            th = int(tw * (card_src.height / card_src.width))
            if th > 890:
                th, tw = 890, int(890 * (card_src.width / card_src.height))

            resized = card_src.resize((tw, th), Image.Resampling.LANCZOS)
            frame = bg_img.copy()
            draw = ImageDraw.Draw(frame)

            for sx, sy, sr, spd, phase in sparkles:
                cy_s = (sy - int(global_frame * spd * 2.2)) % (H - 220) + 120
                cx_s = sx + int(math.sin(global_frame * 0.08 + phase) * 14)
                draw.ellipse([cx_s - sr, cy_s - sr, cx_s + sr, cy_s + sr], fill=(254, 240, 138))

            draw.rounded_rectangle([36, 34, W - 36, 126], radius=26, fill=(255, 253, 249), outline=c_acc, width=5)
            draw.text((W // 2, 80), book_title[:34].upper(), fill=c_pri, font=font_title, anchor="mm")

            draw.rounded_rectangle([165, 144, W - 165, 188], radius=22, fill=(15, 23, 42), outline=c_acc, width=3)
            draw.text((W // 2, 166), top_tag.upper(), fill=(250, 204, 21), font=font_tag, anchor="mm")

            cx, cy = (W - tw) // 2 + offset_x, (H - th) // 2 + 24 + bob_y
            draw.rounded_rectangle([cx - 6, cy + 8, cx + tw + 18, cy + th + 22], radius=24, fill=(15, 23, 42))
            draw.rounded_rectangle([cx - 12, cy - 12, cx + tw + 12, cy + th + 12], radius=22, fill=(255, 255, 255), outline=c_acc, width=4)
            frame.paste(resized, (cx, cy))

            draw.rounded_rectangle([40, H - 134, W - 40, H - 54], radius=36, fill=c_acc, outline=(255, 255, 255), width=4)
            draw.text((W // 2, H - 94), caption.upper(), fill=(255, 255, 255), font=font_cap, anchor="mm")

            bar_w = int((W - 80) * ((global_frame + 1) / max(1, total_frames)))
            draw.rounded_rectangle([40, 14, W - 40, 22], radius=4, fill=(255, 255, 255))
            draw.rounded_rectangle([40, 14, 40 + bar_w, 22], radius=4, fill=c_acc)

            writer.append_data(np.array(frame))
            global_frame += 1

    writer.close()


def _render_deliverables_sync(
    pages_data: list[dict],
    blueprint: dict,
    req: DynamicBookRequest,
    job_dir: Path,
    job_id: str,
    left_animal_uri: str,
    right_animal_uri: str,
) -> str:
    book_title = req.book_title or blueprint.get("book_title", f"{req.theme} Activity Pack")
    tagline = blueprint.get("tagline", "44+ Cute Animals • Tracing • Counting • Matching & Coloring")
    feature_badges = blueprint.get("feature_badges", ["🦁 26 Jungle A–Z Pages", "🎁 Counting & Matching", "🎨 18 Coloring Pages"])
    palette = blueprint["palette"]

    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", book_title).strip("_")
    full_pdf_name = f"{safe_name}_{len(pages_data)}_Pages.pdf"
    full_pdf_path = job_dir / full_pdf_name

    first_idx: dict[str, int] = {}
    for idx, item in enumerate(pages_data):
        if item["kind"] not in first_idx:
            first_idx[item["kind"]] = idx

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        workbook_html_path = tmp_dir / "workbook.html"
        workbook_html_path.write_text(
            Template(WORKBOOK_HTML).render(
                pages=pages_data,
                p=palette,
                theme=req.theme,
                book_title=book_title,
                tagline=tagline,
                feature_badges=feature_badges,
                age_group=req.age_group,
                total_pages=len(pages_data),
            ),
            encoding="utf-8",
        )

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 794, "height": 1123})
            JOBS[job_id]["status"] = "rendering_100_page_pdf"
            page.goto(workbook_html_path.as_uri(), wait_until="networkidle", timeout=120000)
            page.evaluate("document.fonts.ready")
            page.pdf(path=str(full_pdf_path), format="A4", print_background=True)

            JOBS[job_id]["status"] = "rendering_cover_mockup_and_video"
            preview_map: dict[str, Path] = {}
            for kind, pg_idx in first_idx.items():
                shot = tmp_dir / f"prev_{kind}.png"
                page.locator(".page").nth(pg_idx).screenshot(path=str(shot))
                preview_map[kind] = shot

            flatlay_uris: list[str] = []
            for pg_idx in [2, 13, 32, 43, 53, 63, 73, 82]:
                if pg_idx < len(pages_data):
                    fl_shot = tmp_dir / f"fl_{pg_idx}.png"
                    page.locator(".page").nth(pg_idx).screenshot(path=str(fl_shot))
                    flatlay_uris.append(fl_shot.as_uri())
            while len(flatlay_uris) < 8 and preview_map:
                flatlay_uris.append(next(iter(preview_map.values())).as_uri())

            words = book_title.strip().split()
            mid = (len(words) + 1) // 2
            line_1 = " ".join(words[:mid]) if len(words) > 1 else book_title
            line_2 = " ".join(words[mid:]) if len(words) > 1 else "ACTIVITY PACK"

            fl_html = tmp_dir / "flatlay.html"
            fl_html.write_text(
                Template(FLATLAY_COVER_HTML).render(
                    p=palette, line_1=line_1, line_2=line_2, age_group=req.age_group,
                    total_pages=len(pages_data), sheet_uris=flatlay_uris[:8],
                    left_animal_uri=left_animal_uri, right_animal_uri=right_animal_uri,
                ),
                encoding="utf-8",
            )
            c_page = browser.new_page(viewport={"width": 1600, "height": 1280})
            c_page.goto(fl_html.as_uri(), wait_until="load", timeout=60000)
            c_page.evaluate("document.fonts.ready")
            flatlay_cover_png = job_dir / "listing_1_main_cover.png"
            c_page.screenshot(path=str(flatlay_cover_png))

            showcase_kinds = ["alphabet", "counting", "matching", "pattern", "odd_one_out", "coloring"]
            showcase_uris = [preview_map[k].as_uri() for k in showcase_kinds if k in preview_map]
            while len(showcase_uris) < 6 and preview_map:
                showcase_uris.append(next(iter(preview_map.values())).as_uri())

            mk_html = tmp_dir / "mockup.html"
            mk_html.write_text(
                Template(MOCKUP_HTML).render(p=palette, book_title=book_title, total_pages=len(pages_data), page_uris=showcase_uris[:6]),
                encoding="utf-8",
            )
            m_page = browser.new_page(viewport={"width": 1600, "height": 2000})
            m_page.goto(mk_html.as_uri(), wait_until="load", timeout=60000)
            m_page.evaluate("document.fonts.ready")
            mockup_png = job_dir / "listing_2_inside_preview.png"
            m_page.screenshot(path=str(mockup_png))
            browser.close()

        reader = PdfReader(str(full_pdf_path))
        writer = PdfWriter()
        sample_indices = sorted(set(list(first_idx.values())[:9] + [len(reader.pages) - 1]))
        for s_idx in sample_indices[:10]:
            if s_idx < len(reader.pages):
                writer.add_page(reader.pages[s_idx])
        with open(job_dir / "Free_10_Page_Sample.pdf", "wb") as f_samp:
            writer.write(f_samp)

        video_slides: list[tuple[Path, str, str]] = [
            (flatlay_cover_png, "★ BESTSELLER PACK ★", f"{len(pages_data)}+ Printable Pages • Ages {req.age_group}")
        ]
        for k, tag, cap in [
            ("alphabet", "ALPHABET TRACING", "26 Different Animals A–Z"),
            ("counting", "EARLY MATH", "Count Festive Animals 1 to 15"),
            ("matching", "VISUAL SKILLS", "Animal Twin Match-Up Puzzles"),
            ("pattern", "BRAIN LOGIC", "What Comes Next? Animal Patterns"),
            ("odd_one_out", "CRITICAL THINKING", "Spot the Odd Animal Out"),
            ("coloring", "CREATIVE ART", "18 Bold-Line Coloring Pages"),
        ]:
            if k in preview_map:
                video_slides.append((preview_map[k], tag, cap))
        video_slides.append((mockup_png, "INSTANT PDF DOWNLOAD", "Print Unlimited Copies at Home!"))

        _build_promo_video_sync(job_dir / "promo_preview_video.mp4", video_slides, palette, book_title)

    return full_pdf_name


# ==============================================================================
# 6. ASYNC PIPELINE & FASTAPI ENDPOINTS
# ==============================================================================
async def run_book_pipeline(job_id: str, req: DynamicBookRequest):
    theme_slug = re.sub(r"[^a-z0-9]+", "_", req.theme.lower()).strip("_")
    job_dir = OUTPUT_ROOT / f"{theme_slug}_{job_id}"
    cache_dir = CACHE_ROOT / theme_slug
    job_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        JOBS[job_id]["status"] = "ai_planning_curriculum"
        blueprint = await asyncio.to_thread(_generate_curriculum_blueprint_sync, req, cache_dir)

        remaining = max(10, req.total_pages - 29)
        n_coloring = max(4, round(remaining * 0.26))
        n_counting = max(3, round(remaining * 0.21))
        n_matching = max(1, round(remaining * 0.14))
        n_pattern = max(1, round(remaining * 0.14))
        n_odd = max(1, round(remaining * 0.14))
        n_paths = max(1, remaining - (n_coloring + n_counting + n_matching + n_pattern + n_odd))

        all_upper = list(string.ascii_uppercase)
        alpha_map = {x["letter"].upper(): x["animal"] for x in blueprint.get("alphabets", [])}
        alpha_animals = [(ltr, alpha_map.get(ltr, f"{req.theme} {ltr}")) for ltr in all_upper]

        coloring_animals = list(blueprint.get("coloring_animals", []))
        while len(coloring_animals) < n_coloring:
            coloring_animals.append(f"Cute {alpha_animals[len(coloring_animals) % 26][1]}")
        coloring_animals = coloring_animals[:n_coloring]

        # 45 unique image tasks (1 Cover + 26 A-Z Animals + 18 Coloring Pages)
        sample_cast = ", ".join([a for _, a in alpha_animals[:5]])
        tasks: list[tuple[str, Path, int, str]] = [
            (
                f"Bestselling children's storybook illustration for '{req.theme}' featuring cute baby {sample_cast} celebrating together in a cheerful scenic landscape, {req.art_style_prompt}, ultra crisp, vivid colors, no text, no letters",
                cache_dir / "cover.png",
                1001,
                "cover",
            )
        ]
        for i, (ltr, animal) in enumerate(alpha_animals):
            tasks.append((
                f"Single cute baby {animal} ({req.theme}), {req.art_style_prompt}, large centered full body character, isolated on pure solid white background, no text, no letters",
                cache_dir / f"alpha_{ltr}.png",
                2000 + i,
                "sticker",
            ))
        for i, animal in enumerate(coloring_animals):
            tasks.append((
                f"Kids coloring book page of a cute {animal} ({req.theme}), very thick bold clean black ink outlines only, pure white background, zero shading, zero gray tones, large simple shapes for toddlers, centered, no text",
                cache_dir / f"coloring_{i}.png",
                4000 + i,
                "coloring",
            ))

        total_imgs = len(tasks)
        JOBS[job_id]["status"] = f"generating_hd_animal_pngs (0/{total_imgs})"

        with tempfile.TemporaryDirectory() as fallback_tmp_str:
            fallback_tmp = Path(fallback_tmp_str)
            resolved_paths: dict[str, Path] = {}

            def _run_images():
                done = 0
                with ThreadPoolExecutor(max_workers=2) as pool:
                    future_map = {
                        pool.submit(_generate_animal_png_sync, pr, pt, fallback_tmp, sd, md): pt.name
                        for pr, pt, sd, md in tasks
                    }
                    for fut, fname in future_map.items():
                        resolved_paths[fname] = fut.result()
                        done += 1
                        JOBS[job_id]["status"] = f"generating_hd_animal_pngs ({done}/{total_imgs})"

            await asyncio.to_thread(_run_images)

            cover_uri = resolved_paths["cover.png"].as_uri()
            alpha_uris = {ltr: resolved_paths[f"alpha_{ltr}.png"].as_uri() for ltr in all_upper}
            coloring_uris = [resolved_paths[f"coloring_{i}.png"].as_uri() for i in range(n_coloring)]
            all_stickers = list(alpha_uris.values())

            pages_data: list[dict] = [
                {"kind": "cover", "cover_uri": cover_uri},
                {"kind": "welcome", "animal_uri": alpha_uris["L"]},
            ]
            for ltr, animal in alpha_animals:
                distractors = random.sample([l for l in all_upper if l != ltr], 5)
                hunt = distractors + [ltr, ltr]
                random.shuffle(hunt)
                pages_data.append({"kind": "alphabet", "letter": ltr, "animal": animal, "hunt": hunt, "animal_uri": alpha_uris[ltr]})

            # Reuse distinct A-Z animals for Counting pages 1..15
            for n in range(1, n_counting + 1):
                ltr_pick, animal_pick = alpha_animals[(n - 1) % 26]
                pages_data.append({
                    "kind": "counting",
                    "count_val": n,
                    "animal_label": animal_pick,
                    "animal_uri": alpha_uris[ltr_pick],
                    "icon_px": 74 if n <= 8 else (60 if n <= 12 else 52),
                })

            for idx in range(n_matching):
                chosen = random.sample(all_stickers, 4)
                right = list(chosen)
                while right == chosen:
                    random.shuffle(right)
                pages_data.append({"kind": "matching", "idx": idx + 1, "pairs": [{"left": l, "right": r} for l, r in zip(chosen, right)]})

            for idx in range(n_pattern):
                a, b, c = random.sample(all_stickers, 3)
                pages_data.append({"kind": "pattern", "idx": idx + 1, "sequences": [[a, b, a, b, a], [a, a, b, a, a], [a, b, c, a, b], [b, a, b, a, b]]})

            for idx in range(n_odd):
                rows = []
                for _ in range(2):
                    u1, u2 = random.sample(all_stickers, 2)
                    row = [u1, u1, u1, u2]
                    random.shuffle(row)
                    rows.append(row)
                pages_data.append({"kind": "odd_one_out", "idx": idx + 1, "rows": rows})

            for idx in range(n_paths):
                trails = random.sample(all_stickers, 4)
                pages_data.append({"kind": "paths", "idx": idx + 1, "trails": [{"animal_uri": trails[r], "style": (idx + r) % 3} for r in range(4)]})

            for idx, animal in enumerate(coloring_animals):
                pages_data.append({"kind": "coloring", "subject": animal.upper(), "coloring_uri": coloring_uris[idx]})

            pages_data.append({"kind": "certificate", "animal_uri": alpha_uris["E"]})

            full_pdf_name = await asyncio.to_thread(
                _render_deliverables_sync,
                pages_data,
                blueprint,
                req,
                job_dir,
                job_id,
                alpha_uris["L"],
                alpha_uris["E"],
            )

        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["output_dir"] = str(job_dir)
        JOBS[job_id]["files"] = [
            full_pdf_name,
            "Free_10_Page_Sample.pdf",
            "listing_1_main_cover.png",
            "listing_2_inside_preview.png",
            "promo_preview_video.mp4",
        ]
    except Exception as e:
        traceback.print_exc()
        JOBS[job_id]["status"] = f"failed: {str(e)}"


@app.post("/generate-book")
async def create_book(req: DynamicBookRequest, background_tasks: BackgroundTasks):
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"job_id": job_id, "theme": req.theme, "total_pages": req.total_pages, "status": "queued"}
    background_tasks.add_task(run_book_pipeline, job_id, req)
    return {"message": f"Started '{req.book_title or req.theme}' generation.", "job_id": job_id, "check_status_url": f"/status/{job_id}"}


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return JOBS[job_id]


@app.get("/download/{job_id}/{filename}")
async def download_file(job_id: str, filename: str):
    job = JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Job not completed or not found")
    file_path = Path(job["output_dir"]) / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path=file_path, filename=filename)


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)