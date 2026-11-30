import asyncio
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import string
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
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, Field
from pypdf import PdfReader, PdfWriter
from starlette.middleware.cors import CORSMiddleware
import uvicorn

# --- CONFIGURATION ---
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
  raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

client = genai.Client(api_key=API_KEY)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = BASE_DIR / "outputs"
CACHE_ROOT = OUTPUT_ROOT / "animal_png_cache"
OUTPUT_ROOT.mkdir(exist_ok=True)
CACHE_ROOT.mkdir(exist_ok=True)

app = FastAPI(title="AI Multi-Animal Kids Book & Video Automation Engine")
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
      default="Dinosaurs",
      description=(
          "Any animal or kids theme: Dinosaurs, Jungle Animals, Ocean"
          " Creatures, Farm Animals, Forest Animals, Arctic Animals, etc."
      ),
  )
  book_title: str | None = Field(
      default=None,
      description="Optional custom title. Leave null for AI-generated title.",
  )
  age_group: str = Field(default="3-5")
  total_pages: int = Field(default=100, ge=30, le=120)
  art_style_prompt: str = Field(
      default=(
          "Cute kawaii baby animal children's storybook illustration, big"
          " expressive eyes, clean bold outlines, cheerful studio white"
          " background"
      ),
  )


# --- MODEL DISCOVERY & TEXT PLANNER ---
def _get_available_models() -> list[str]:
  global _CACHED_MODELS
  if _CACHED_MODELS:
    return _CACHED_MODELS
  try:
    _CACHED_MODELS = [
        m.name.replace("models/", "") for m in client.models.list()
    ]
  except Exception as e:
    print(f"Model list warning: {e}")
  return _CACHED_MODELS


def _resolve_text_models() -> list[str]:
  available = _get_available_models()
  preferred = [
      "gemini-3.5-flash-lite",
      "gemini-3.5-flash",
      "gemini-3.8-flash-lite",
      "gemini-3.8-flash",
      "gemini-3.0-flash-lite",
      "gemini-3.0-flash",
  ]
  ordered = [m for m in preferred if m in available]
  blocked_keywords = (
      "2.5",
      "2.0",
      "image",
      "imagen",
      "embedding",
      "tts",
      "veo",
      "lyria",
      "aqa",
      "robotics",
  )
  for name in available:
    if (
        "gemini" in name
        and not any(k in name for k in blocked_keywords)
        and name not in ordered
    ):
      ordered.append(name)
  return ordered or ["gemini-3.5-flash-lite", "gemini-3.5-flash"]


def _is_transient_error(err: Exception) -> bool:
  msg = str(err).upper()
  return any(
      code in msg
      for code in [
          "503",
          "429",
          "UNAVAILABLE",
          "RESOURCE_EXHAUSTED",
          "DEADLINE_EXCEEDED",
          "OVERLOADED",
      ]
  )


def _call_gemini_json_sync(prompt: str) -> dict:
  models_to_try = _resolve_text_models()
  last_err = None

  for attempt in range(5):
    model_name = models_to_try[attempt % len(models_to_try)]
    try:
      res = client.models.generate_content(
          model=model_name,
          contents=prompt,
          config=types.GenerateContentConfig(
              response_mime_type="application/json"
          ),
      )
      raw_text = res.text.strip()
      if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()
      return json.loads(raw_text)
    except Exception as e:
      last_err = e
      if _is_transient_error(e):
        wait_sec = 3 * (attempt + 1)
        time.sleep(wait_sec)
        continue
      print(f"Model {model_name} error: {e}")

  raise RuntimeError(f"Gemini text generation failed: {last_err}")


# --- REAL PNG IMAGE GENERATOR (GEMINI PAID -> HF FLUX -> FREE POLLINATIONS) ---
def _make_white_transparent(img: Image.Image) -> Image.Image:
  rgba = img.convert("RGBA")
  arr = np.array(rgba)
  # Convert near-white background pixels to transparent so animal stickers sit cleanly on cards
  white_mask = (arr[:, :, 0] > 238) & (arr[:, :, 1] > 238) & (arr[:, :, 2] > 238)
  arr[white_mask, 3] = 0
  return Image.fromarray(arr, mode="RGBA")


def _convert_to_crisp_coloring_bw(img: Image.Image) -> Image.Image:
  gray = img.convert("L")
  # Pure black outlines on pure white background for home printing
  bw = gray.point(lambda x: 0 if x < 175 else 255)
  return bw.convert("RGB")


def _try_gemini_paid_image(prompt: str) -> Image.Image | None:
  global _GEMINI_IMAGE_BLOCKED
  if _GEMINI_IMAGE_BLOCKED:
    return None
  try:
    res = client.models.generate_content(
        model="gemini-3.1-flash-image",
        contents=[prompt],
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    candidates = res.candidates or []
    if candidates and candidates[0].content and candidates[0].content.parts:
      for part in candidates[0].content.parts:
        if part.inline_data is not None and part.inline_data.data:
          return Image.open(BytesIO(part.inline_data.data))
  except Exception as e:
    err_str = str(e)
    if "limit: 0" in err_str or "NOT_FOUND" in err_str or "429" in err_str:
      _GEMINI_IMAGE_BLOCKED = True
      print(
          "Gemini image model unavailable on Free Tier; using free PNG"
          " generator."
      )
  return None


def _try_huggingface_image(prompt: str) -> Image.Image | None:
  if not HF_TOKEN:
    return None
  url = "[https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell](https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell)"
  payload = json.dumps({"inputs": prompt}).encode("utf-8")
  req = urllib.request.Request(
      url,
      data=payload,
      headers={
          "Authorization": f"Bearer {HF_TOKEN}",
          "Content-Type": "application/json",
      },
      method="POST",
  )
  try:
    with urllib.request.urlopen(req, timeout=45) as resp:
      return Image.open(BytesIO(resp.read()))
  except Exception as e:
    print(f"HF image warning: {e}")
    return None


def _try_pollinations_image(
    prompt: str, seed: int, width: int = 768, height: int = 768
) -> Image.Image | None:
  encoded = urllib.parse.quote(prompt)
  url = (
      f"[https://image.pollinations.ai/prompt/](https://image.pollinations.ai/prompt/){encoded}"
      f"?width={width}&height={height}&nologo=true&seed={seed}&model=flux"
  )
  req = urllib.request.Request(
      url,
      headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
  )
  for attempt in range(3):
    try:
      with urllib.request.urlopen(req, timeout=50) as resp:
        raw = resp.read()
        if len(raw) > 2500:
          return Image.open(BytesIO(raw))
    except Exception as e:
      print(f"Pollinations retry {attempt + 1}/3: {e}")
      time.sleep(2 * (attempt + 1))
  return None


def _generate_animal_png_sync(
    prompt: str,
    out_path: Path,
    seed: int,
    mode: str = "sticker",  # "cover" | "sticker" | "coloring"
) -> Path:
  if out_path.exists() and out_path.stat().st_size > 3000:
    return out_path

  w, h = (960, 640) if mode == "cover" else (768, 768)
  img = (
      _try_gemini_paid_image(prompt)
      or _try_huggingface_image(prompt)
      or _try_pollinations_image(prompt, seed=seed, width=w, height=h)
  )

  if img is not None:
    if mode == "sticker":
      processed = _make_white_transparent(img)
    elif mode == "coloring":
      processed = _convert_to_crisp_coloring_bw(img)
    else:
      processed = img.convert("RGB")
    processed.save(out_path, format="PNG")
    return out_path

  # Fallback placeholder only if offline
  fallback = Image.new("RGB", (w, h), (255, 255, 255))
  fallback.save(out_path, format="PNG")
  return out_path


# --- 45-ANIMAL CURRICULUM BLUEPRINT ---
def _ai_generate_animal_blueprint_sync(
    req: DynamicBookRequest, cache_dir: Path
) -> dict:
  bp_path = cache_dir / "animal_blueprint.json"
  if bp_path.exists():
    try:
      data = json.loads(bp_path.read_text(encoding="utf-8"))
      if (
          len(data.get("alphabets", [])) >= 26
          and len(data.get("coloring_animals", [])) >= 18
      ):
        return data
    except Exception:
      pass

  prompt = f"""
    You are a children's book curriculum designer creating a 100-page "{req.theme}" workbook for ages {req.age_group}.
    Every single page must feature a DIFFERENT animal or creature—never trees, plants, rocks, or inanimate objects!

    Return strictly valid JSON with these exact keys:
    1. "book_title": Catchy commercial title (2-4 words, e.g. "DINOSAUR ADVENTURE WORKBOOK").
    2. "tagline": Short subtitle (max 65 characters).
    3. "palette": {{"primary": "#...", "secondary": "#...", "accent": "#...", "soft_bg": "#..."}} (rich primary/secondary readable with white text, very light pastel soft_bg).
    4. "feature_badges": Array of 3 short highlights with emojis (e.g. ["🦕 26 Dino Letters", "🔢 Animal Counting", "🎨 18 Coloring Pages"]).
    5. "alphabets": Array of 26 objects [{{"letter": "A", "animal": "AnimalStartingWithA"}}, ... up to Z]. Every single item MUST be a real animal or dinosaur starting with that letter (e.g., Allosaurus, Brachiosaurus, Carnotaurus... or Alligator, Bear, Cheetah...).
    6. "counting_animals": Array of 15 DIFFERENT cute animals/dinosaurs (1-2 words each, e.g. ["Baby T-Rex", "Triceratops", "Stegosaurus", "Pterodactyl", "Brachiosaurus", ...]) for counting pages 1 to 15. No plants or objects!
    7. "coloring_animals": Array of 18 DIFFERENT adorable animals/dinosaurs with fun action poses (2-3 words each, max 18 chars, e.g. ["Happy T-Rex", "Flying Pterodactyl", "Baby Triceratops", ...]) for full-page coloring.
    """
  blueprint = _call_gemini_json_sync(prompt)
  bp_path.write_text(json.dumps(blueprint, indent=2), encoding="utf-8")
  return blueprint


# --- SINGLE-PAGE A4 HTML TEMPLATE ---
SINGLE_PAGE_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="[https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Codystar&family=Fredoka:wght@500;600;700&display=swap](https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Codystar&family=Fredoka:wght@500;600;700&display=swap)" rel="stylesheet">
<style>
  @page { size: A4; margin: 0; }
  html, body {
    margin: 0; padding: 0; width: 210mm; height: 297mm;
    font-family: 'Fredoka', sans-serif; color: #1E293B; overflow: hidden;
    background: #FFFFFF;
  }
  .page-wrap {
    width: 210mm; height: 297mm; padding: 9mm; box-sizing: border-box;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .inner-frame {
    width: 100%; height: 100%; border: 4px solid {{ p.primary }}; border-radius: 22px;
    padding: 8mm; box-sizing: border-box; display: flex; flex-direction: column;
    justify-content: space-between; background: {{ p.soft_bg }};
  }
  .top-banner {
    background: linear-gradient(135deg, {{ p.primary }}, {{ p.secondary }});
    color: #fff; border-radius: 14px; padding: 9px 16px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .banner-title { font-family: 'Bubblegum Sans', cursive; font-size: 20pt; }
  .banner-pill { background: #FFF; color: {{ p.primary }}; font-weight: 700; padding: 4px 14px; border-radius: 20px; font-size: 10.5pt; }
  .instruction { text-align: center; font-size: 13pt; color: #334155; font-weight: 600; }
  .trace-line {
    font-family: 'Codystar', cursive; font-size: 42pt; letter-spacing: 11px;
    text-align: center; border-bottom: 2px dashed #94A3B8; padding: 4px 0; color: #000;
    white-space: nowrap;
  }
  .bubble-letter {
    font-family: 'Bubblegum Sans', cursive; font-size: 78pt; line-height: 1;
    color: #FFF; -webkit-text-stroke: 4px {{ p.primary }};
    text-shadow: 4px 4px 0px {{ p.accent }};
  }
  .card-box {
    border: 3px solid {{ p.secondary }}; border-radius: 16px; padding: 8px 12px;
    background: #FFFFFF; text-align: center;
  }
  .hunt-letter {
    display: inline-block; width: 40px; height: 40px; line-height: 40px;
    border: 2.5px solid {{ p.primary }}; border-radius: 50%; margin: 0 4px;
    font-size: 18pt; font-weight: 700; background: #fff;
  }
  .count-stage {
    width: 100%; box-sizing: border-box;
    background: #FFF; border: 3px dashed {{ p.accent }}; border-radius: 18px;
    padding: 10px; display: flex; flex-wrap: wrap; justify-content: center; gap: 8px;
    min-height: 54mm; align-items: center;
  }
  .ten-frame {
    width: 100%; max-width: 165mm; margin: 0 auto;
    display: grid; grid-template-columns: repeat(10, 1fr); gap: 5px;
  }
  .tf-cell {
    height: 13mm; border: 2.5px solid {{ p.secondary }}; border-radius: 6px; background: #fff;
  }
  .match-row { display: flex; justify-content: space-between; align-items: center; padding: 4px 16mm; }
  .match-card {
    width: 82px; height: 82px; border: 3px solid {{ p.primary }}; border-radius: 16px;
    padding: 6px; box-sizing: border-box; background: #fff;
    display: flex; align-items: center; justify-content: center;
  }
  .anchor-dot { width: 15px; height: 15px; border-radius: 50%; background: {{ p.secondary }}; }
  .pattern-row {
    width: 100%; box-sizing: border-box;
    display: flex; justify-content: space-around; align-items: center;
    background: #fff; border: 2.5px solid #CBD5E1; border-radius: 16px; padding: 8px 12px;
  }
  .mystery-box {
    width: 58px; height: 58px; border: 3px dashed {{ p.primary }}; border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 25pt; font-weight: 700; color: {{ p.primary }}; background: {{ p.soft_bg }};
  }
  .odd-row { display: flex; justify-content: space-around; align-items: center; margin: 8mm 0; }
  .odd-card {
    width: 102px; height: 102px; padding: 8px; box-sizing: border-box;
    border: 3px solid #CBD5E1; border-radius: 18px; background: #fff;
    display: flex; align-items: center; justify-content: center;
  }
  .coloring-stage {
    width: 156mm; height: 168mm; margin: 0 auto; background: #fff;
    border-radius: 14px; display: flex; align-items: center; justify-content: center;
  }
  .coloring-stage img { max-width: 100%; max-height: 100%; object-fit: contain; }
  .footer { text-align: center; font-size: 9.5pt; color: #64748B; font-weight: 600; }
</style>
</head>
<body>

{% if page.kind == 'cover' %}
  <div class="page-wrap" style="background: linear-gradient(155deg, {{ p.primary }} 0%, {{ p.secondary }} 100%);">
    <div style="width:100%; height:100%; border: 6px dashed {{ p.accent }}; border-radius: 26px; background: #FFFDF9; padding: 9mm; box-sizing: border-box; display:flex; flex-direction:column; justify-content:space-between; text-align:center; position:relative;">
      <div style="position:absolute; top:11mm; right:8mm; width:32mm; height:32mm; background:{{ p.accent }}; color:#fff; border-radius:50%; border:4px solid #fff; box-shadow:0 6px 14px rgba(0,0,0,0.2); display:flex; flex-direction:column; justify-content:center; align-items:center; transform:rotate(12deg);">
        <span style="font-size:20pt; font-weight:700; line-height:1;">{{ total_pages }}</span>
        <span style="font-size:8.5pt; font-weight:700; letter-spacing:1px;">PAGES</span>
      </div>
      <div>
        <span style="background:{{ p.secondary }}; color:#fff; padding:6px 20px; border-radius:24px; font-size:11.5pt; font-weight:700; letter-spacing:1.2px;">
          AGES {{ age_group }} • PRINTABLE EDITION
        </span>
        <h1 style="font-family:'Bubblegum Sans', cursive; font-size:36pt; color:{{ p.primary }}; margin: 4mm 0 2mm 0; line-height:1.05; text-shadow: 3px 3px 0px #FDE68A;">
          {{ book_title.upper() }}
        </h1>
        <p style="font-size:13pt; color:{{ p.secondary }}; font-weight:700; margin:0;">{{ tagline }}</p>
      </div>
      <div style="width:166mm; height:112mm; margin: 2mm auto; border-radius:20px; overflow:hidden; border:5px solid {{ p.accent }}; box-shadow:0 10px 24px rgba(0,0,0,0.16);">
        <img src="{{ page.cover_uri }}" style="width:100%; height:100%; object-fit:cover;">
      </div>
      <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:8px;">
        {% for badge in feature_badges %}
        <div style="background:{{ p.soft_bg }}; border:2px solid {{ p.primary }}; border-radius:12px; padding:8px; font-size:10.5pt; font-weight:700; color:#1E293B;">{{ badge }}</div>
        {% endfor %}
      </div>
      <div style="background:{{ p.secondary }}; color:#fff; padding:10px; border-radius:14px; font-size:12.5pt; font-weight:700;">
        Instant Digital A4 Download • Print Unlimited Copies at Home
      </div>
    </div>
  </div>

{% elif page.kind == 'welcome' %}
  <div class="page-wrap">
    <div class="inner-frame" style="text-align:center;">
      <div class="top-banner"><span class="banner-title">Welcome Little Explorer!</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div style="margin:auto 0;">
        <img src="{{ page.animal_uri }}" style="width:155px; height:155px; object-fit:contain; margin:0 auto 4mm auto;">
        <h2 style="font-family:'Bubblegum Sans', cursive; font-size:30pt; color:{{ p.primary }}; margin:0 0 8mm 0;">This {{ theme }} Book Belongs To:</h2>
        <div style="border-bottom:4px dashed {{ p.primary }}; width:145mm; height:16mm; margin:0 auto 12mm auto;"></div>
        <div style="display:flex; justify-content:space-around; font-size:16pt; font-weight:700;">
          <div>My Age: __________</div><div>Favorite Animal: ______________</div>
        </div>
      </div>
      <div class="card-box" style="font-size:12.5pt; color:{{ p.secondary }}; font-weight:700;">
        Pro Tip: Print extra copies of favorite animal pages anytime!
      </div>
    </div>
  </div>

{% elif page.kind == 'alphabet' %}
  <div class="page-wrap">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">{{ page.letter }} is for {{ page.animal }}</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div style="display:flex; justify-content:center; align-items:center; gap:24px;">
        <div class="bubble-letter">{{ page.letter }} {{ page.letter.lower() }}</div>
        <img src="{{ page.animal_uri }}" style="width:118px; height:118px; object-fit:contain;">
      </div>
      <div class="instruction">Trace the uppercase and lowercase letters:</div>
      {% for _ in range(3) %}
      <div class="trace-line">{{ page.letter }}{{ page.letter.lower() }} {{ page.letter }}{{ page.letter.lower() }} {{ page.letter }}{{ page.letter.lower() }}</div>
      {% endfor %}
      <div class="card-box">
        <div style="font-size:12.5pt; margin-bottom:6px;">Letter Hunt: Find and circle every <b>"{{ page.letter }}"</b>!</div>
        {% for h in page.hunt %}<span class="hunt-letter">{{ h }}</span>{% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

{% elif page.kind == 'counting' %}
  <div class="page-wrap">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Count {{ page.animal_label }}: Number {{ page.count_val }}</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div class="instruction">1. Point and count the <b>{{ page.animal_label }}</b> aloud:</div>
      <div class="count-stage">
        {% for _ in range(page.count_val) %}
        <img src="{{ page.animal_uri }}" style="width:{{ page.icon_px }}px; height:{{ page.icon_px }}px; object-fit:contain;">
        {% endfor %}
      </div>
      <div class="instruction">2. Color exactly <b>{{ page.count_val }}</b> boxes in the ten-frames:</div>
      <div class="ten-frame">{% for _ in range(20) %}<div class="tf-cell"></div>{% endfor %}</div>
      <div class="instruction">3. Trace the number {{ page.count_val }}:</div>
      <div class="trace-line">{{ page.count_val }}  {{ page.count_val }}  {{ page.count_val }}  {{ page.count_val }}</div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

{% elif page.kind == 'matching' %}
  <div class="page-wrap">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Animal Match-Up #{{ page.idx }}</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div class="instruction">Draw a line from each animal on the left to its matching twin on the right!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:3mm 0;">
        {% for pair in page.pairs %}
        <div class="match-row">
          <div class="match-card"><img src="{{ pair.left }}" style="width:66px; height:66px; object-fit:contain;"></div>
          <div class="anchor-dot"></div>
          <div style="width:45mm; border-bottom:2px dotted #CBD5E1;"></div>
          <div class="anchor-dot"></div>
          <div class="match-card"><img src="{{ pair.right }}" style="width:66px; height:66px; object-fit:contain;"></div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

{% elif page.kind == 'pattern' %}
  <div class="page-wrap">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Animal Patterns #{{ page.idx }}</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div class="instruction">Look at each animal row and draw what comes next in the <b>?</b> box!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:3mm 0;">
        {% for seq in page.sequences %}
        <div class="pattern-row">
          {% for u in seq %}<img src="{{ u }}" style="width:58px; height:58px; object-fit:contain;">{% endfor %}
          <div class="mystery-box">?</div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

{% elif page.kind == 'odd_one_out' %}
  <div class="page-wrap">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Spot the Odd Animal Out #{{ page.idx }}</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div class="instruction">Circle the one animal in each row that is different from the rest!</div>
      {% for row in page['rows'] %}
      <div class="odd-row">
        {% for u in row %}<div class="odd-card"><img src="{{ u }}" style="width:82px; height:82px; object-fit:contain;"></div>{% endfor %}
      </div>
      {% endfor %}
      <div class="card-box" style="font-size:12.5pt;">Brain Bonus: Name all the animals you see on this page!</div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

{% elif page.kind == 'paths' %}
  <div class="page-wrap">
    <div class="inner-frame">
      <div class="top-banner"><span class="banner-title">Animal Trail Paths #{{ page.idx }}</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div class="instruction">Help each animal follow the dotted trail from left to right!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:3mm 0;">
        {% for trail in page.trails %}
        <div style="display:flex; align-items:center; justify-content:space-between; padding:0 4mm;">
          <img src="{{ trail.animal_uri }}" style="width:74px; height:74px; object-fit:contain;">
          <svg width="430" height="80" viewBox="0 0 430 80">
            {% if trail.style == 0 %}
            <path d="M 10 40 L 115 12 L 215 68 L 315 12 L 420 40" stroke="#334155" stroke-width="5" stroke-dasharray="11,9" fill="none" stroke-linejoin="round"/>
            {% elif trail.style == 1 %}
            <path d="M 10 40 Q 115 -5, 215 40 T 420 40" stroke="#334155" stroke-width="5" stroke-dasharray="11,9" fill="none"/>
            {% else %}
            <path d="M 10 40 C 105 -10, 145 90, 215 40 S 325 -10, 420 40" stroke="#334155" stroke-width="5" stroke-dasharray="11,9" fill="none"/>
            {% endif %}
          </svg>
          <div style="width:36px; height:36px; border-radius:50%; background:{{ p.accent }}; color:#fff; display:flex; align-items:center; justify-content:center; font-size:18pt; font-weight:700;">★</div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

{% elif page.kind == 'coloring' %}
  <div class="page-wrap">
    <div class="inner-frame" style="background:#FFFFFF;">
      <div class="top-banner"><span class="banner-title">Color & Spell: {{ page.subject }}</span><span class="banner-pill">PAGE {{ page.num }}</span></div>
      <div class="coloring-stage"><img src="{{ page.coloring_uri }}"></div>
      <div class="trace-line" style="font-size:{{ '23pt' if page.subject|length > 12 else '34pt' }}; letter-spacing:{{ '5px' if page.subject|length > 12 else '10px' }}; border-top:2px dashed #94A3B8;">{{ page.subject }}</div>
      <div class="footer">{{ book_title }} • Ages {{ age_group }}</div>
    </div>
  </div>

{% elif page.kind == 'certificate' %}
  <div class="page-wrap" style="background:{{ p.soft_bg }};">
    <div class="inner-frame" style="border: 8px double {{ p.primary }}; text-align:center; background:#FFFDF9;">
      <div>
        <span style="background:{{ p.accent }}; color:#fff; padding:6px 20px; border-radius:20px; font-size:12pt; font-weight:700;">OFFICIAL AWARD</span>
        <h1 style="font-family:'Bubblegum Sans', cursive; font-size:36pt; color:{{ p.primary }}; margin:5mm 0 2mm 0;">SUPER STAR CERTIFICATE</h1>
        <p style="font-size:14.5pt; color:{{ p.secondary }}; font-weight:700; margin:0;">Certificate of Preschool Achievement</p>
      </div>
      <div>
        <img src="{{ page.animal_uri }}" style="width:120px; height:120px; object-fit:contain; margin:0 auto 4mm auto;">
        <p style="font-size:14.5pt; margin:4px 0;">This certificate is proudly awarded to</p>
        <div style="border-bottom:4px solid #1E293B; width:145mm; margin:10mm auto 5mm auto; height:10mm;"></div>
        <p style="font-size:14.5pt; line-height:1.45;">for completing all <b>{{ total_pages }} pages</b> of the<br><b style="color:{{ p.primary }}; font-size:17pt;">{{ book_title }}!</b></p>
        <div style="font-size:44pt; color:{{ p.accent }}; margin:4mm 0; letter-spacing:8px;">★ ★ ★ ★ ★</div>
      </div>
      <div style="display:flex; justify-content:space-around; margin-bottom:4mm; font-size:12.5pt; font-weight:700;">
        <div>Date: _____________________</div><div>Parent / Teacher: _____________________</div>
      </div>
    </div>
  </div>
{% endif %}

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
    align-items: center; justify-content: space-between; padding: 65px; box-sizing: border-box;
    overflow: hidden;
  }
  .headline-card {
    background: #FFFDF9; border: 6px dashed {{ p.accent }}; border-radius: 32px;
    padding: 32px 54px; text-align: center; box-shadow: 0 20px 45px rgba(0,0,0,0.3);
    width: 100%; box-sizing: border-box;
  }
  .grid-showcase { display: grid; grid-template-columns: repeat(3, 1fr); gap: 36px; width: 100%; margin: auto 0; }
  .sheet { background: #fff; padding: 12px; border-radius: 18px; box-shadow: 0 22px 40px rgba(0,0,0,0.38); }
  .sheet img { width: 100%; display: block; border-radius: 10px; }
  .s1 { transform: rotate(-3deg); } .s2 { transform: translateY(-14px); } .s3 { transform: rotate(3deg); }
  .s4 { transform: rotate(2.5deg); } .s5 { transform: translateY(10px); } .s6 { transform: rotate(-2.5deg); }
  .bottom-strip {
    background: {{ p.accent }}; color: #fff; font-size: 30px; font-weight: 700;
    padding: 22px 48px; border-radius: 50px; box-shadow: 0 12px 30px rgba(0,0,0,0.28);
  }
</style>
</head>
<body>
  <div class="headline-card">
    <div style="font-size:26px; font-weight:700; color:{{ p.secondary }}; letter-spacing:2px;">LOOK INSIDE • INSTANT DIGITAL DOWNLOAD</div>
    <div style="font-family:'Bubblegum Sans', cursive; font-size:68px; color:{{ p.primary }}; line-height:1.05; margin-top:8px;">
      {{ total_pages }} FUN {{ theme.upper() }} WORKSHEETS
    </div>
  </div>
  <div class="grid-showcase">
    {% for u in page_uris %}
    <div class="sheet s{{ loop.index }}"><img src="{{ u }}"></div>
    {% endfor %}
  </div>
  <div class="bottom-strip">
    45+ DIFFERENT ANIMALS • TRACING • COUNTING • MATCHING • LOGIC • COLORING
  </div>
</body>
</html>
"""


# --- VIDEO, INDIVIDUAL A4 PDF RENDERING & PYPDF MERGING ---
def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
  h = hex_color.lstrip("#")
  if len(h) != 6:
    return (30, 41, 59)
  return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _build_promo_video_sync(
    video_path: Path,
    slide_specs: list[tuple[Path, str]],
    palette: dict,
    book_title: str,
):
  W, H = 720, 1280
  fps = 24
  c_pri = _hex_to_rgb(palette["primary"])
  c_sec = _hex_to_rgb(palette["secondary"])
  c_acc = _hex_to_rgb(palette["accent"])

  grad = np.zeros((H, W, 3), dtype=np.uint8)
  for y in range(H):
    t = y / (H - 1)
    grad[y, :] = [
        int(c_pri[0] * (1 - t) + c_sec[0] * t),
        int(c_pri[1] * (1 - t) + c_sec[1] * t),
        int(c_pri[2] * (1 - t) + c_sec[2] * t),
    ]
  bg_img = Image.fromarray(grad, mode="RGB")

  try:
    font_lg = ImageFont.truetype("arialbd.ttf", 36)
    font_sm = ImageFont.truetype("arialbd.ttf", 25)
  except Exception:
    font_lg = ImageFont.load_default()
    font_sm = ImageFont.load_default()

  writer = imageio.get_writer(
      str(video_path),
      fps=fps,
      codec="libx264",
      pixelformat="yuv420p",
      quality=7,
  )

  for slide_idx, (img_path, caption) in enumerate(slide_specs):
    if not img_path.exists():
      continue
    card_src = Image.open(img_path).convert("RGB")
    frames_count = 48 if slide_idx in (0, len(slide_specs) - 1) else 32

    for f_i in range(frames_count):
      progress = f_i / max(1, frames_count - 1)
      scale = 0.94 + 0.06 * progress
      target_w = int(600 * scale)
      target_h = int(target_w * (card_src.height / card_src.width))
      if target_h > 920:
        target_h = 920
        target_w = int(target_h * (card_src.width / card_src.height))

      resized = card_src.resize((target_w, target_h), Image.Resampling.LANCZOS)
      frame = bg_img.copy()
      draw = ImageDraw.Draw(frame)

      draw.rounded_rectangle(
          [45, 45, W - 45, 135],
          radius=28,
          fill=(255, 253, 249),
          outline=c_acc,
          width=5,
      )
      draw.text(
          (W // 2, 90),
          book_title[:32].upper(),
          fill=c_pri,
          font=font_lg,
          anchor="mm",
      )

      cx = (W - target_w) // 2
      cy = (H - target_h) // 2 + 10
      draw.rounded_rectangle(
          [cx - 12, cy - 12, cx + target_w + 12, cy + target_h + 12],
          radius=20,
          fill=(255, 255, 255),
      )
      frame.paste(resized, (cx, cy))

      draw.rounded_rectangle(
          [55, H - 140, W - 55, H - 60], radius=36, fill=c_acc
      )
      draw.text(
          (W // 2, H - 100),
          caption.upper(),
          fill=(255, 255, 255),
          font=font_sm,
          anchor="mm",
      )
      writer.append_data(np.array(frame))

  writer.close()


def _render_individual_pdfs_and_merge_sync(
    pages_data: list[dict],
    blueprint: dict,
    req: DynamicBookRequest,
    job_dir: Path,
    job_id: str,
):
  pages_dir = job_dir / "pages"
  previews_dir = job_dir / "previews"
  pages_dir.mkdir(exist_ok=True)
  previews_dir.mkdir(exist_ok=True)

  tpl = Template(SINGLE_PAGE_HTML)
  book_title = req.book_title or blueprint.get(
      "book_title", f"{req.theme} Activity Workbook"
  )
  tagline = blueprint.get(
      "tagline", "Tracing • Counting • Matching • Logic & Coloring"
  )
  feature_badges = blueprint.get(
      "feature_badges",
      ["🦕 26 Animal Letters", "🔢 Animal Counting", "🎨 Bold Coloring"],
  )
  palette = blueprint["palette"]

  individual_pdfs: list[Path] = []
  preview_map: dict[str, Path] = {}

  with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 794, "height": 1123})

    for idx, p_item in enumerate(pages_data):
      page_num = idx + 1
      p_item["num"] = page_num
      JOBS[job_id]["status"] = (
          f"rendering_a4_pdf_pages ({page_num}/{len(pages_data)})"
      )

      html_str = tpl.render(
          page=p_item,
          p=palette,
          theme=req.theme,
          book_title=book_title,
          tagline=tagline,
          feature_badges=feature_badges,
          age_group=req.age_group,
          total_pages=len(pages_data),
      )
      html_file = pages_dir / f"page_{page_num:03d}.html"
      pdf_file = pages_dir / f"page_{page_num:03d}_{p_item['kind']}.pdf"
      html_file.write_text(html_str, encoding="utf-8")

      page.goto(html_file.as_uri(), wait_until="networkidle", timeout=60000)
      page.evaluate("document.fonts.ready")
      page.pdf(path=str(pdf_file), format="A4", print_background=True)
      individual_pdfs.append(pdf_file)

      kind = p_item["kind"]
      if kind not in preview_map:
        png_shot = previews_dir / f"preview_{kind}.png"
        page.screenshot(path=str(png_shot))
        preview_map[kind] = png_shot

      html_file.unlink(missing_ok=True)

    JOBS[job_id]["status"] = "rendering_store_mockup_and_video"
    showcase_kinds = [
        "alphabet",
        "counting",
        "matching",
        "pattern",
        "odd_one_out",
        "coloring",
    ]
    showcase_uris = [
        preview_map[k].as_uri() for k in showcase_kinds if k in preview_map
    ]
    while len(showcase_uris) < 6 and preview_map:
      showcase_uris.append(next(iter(preview_map.values())).as_uri())

    mockup_html = Template(MOCKUP_HTML).render(
        p=palette,
        theme=req.theme,
        total_pages=len(pages_data),
        page_uris=showcase_uris[:6],
    )
    mockup_html_path = job_dir / "mockup.html"
    mockup_html_path.write_text(mockup_html, encoding="utf-8")

    m_page = browser.new_page(viewport={"width": 1600, "height": 2000})
    m_page.goto(mockup_html_path.as_uri(), wait_until="networkidle", timeout=60000)
    m_page.evaluate("document.fonts.ready")
    mockup_png_path = job_dir / "listing_2_inside_preview.png"
    m_page.screenshot(path=str(mockup_png_path))
    mockup_html_path.unlink(missing_ok=True)
    browser.close()

  if "cover" in preview_map:
    Image.open(preview_map["cover"]).save(job_dir / "listing_1_main_cover.png")

  JOBS[job_id]["status"] = "merging_all_a4_pdfs"
  safe_theme = re.sub(r"[^A-Za-z0-9]+", "_", req.theme).strip("_")
  full_pdf_name = f"{safe_theme}_Activity_Workbook_{len(pages_data)}_Pages.pdf"
  full_pdf_path = job_dir / full_pdf_name

  merger = PdfWriter()
  for pdf_f in individual_pdfs:
    reader = PdfReader(str(pdf_f))
    for pg in reader.pages:
      merger.add_page(pg)
  with open(full_pdf_path, "wb") as f_out:
    merger.write(f_out)

  sample_writer = PdfWriter()
  sample_indices = sorted(
      set([
          0,
          1,
          2,
          min(15, len(individual_pdfs) - 1),
          min(28, len(individual_pdfs) - 1),
          min(43, len(individual_pdfs) - 1),
          min(53, len(individual_pdfs) - 1),
          min(63, len(individual_pdfs) - 1),
          min(82, len(individual_pdfs) - 1),
          len(individual_pdfs) - 1,
      ])
  )
  for s_idx in sample_indices[:10]:
    r_sub = PdfReader(str(individual_pdfs[s_idx]))
    sample_writer.add_page(r_sub.pages[0])
  with open(job_dir / "Free_10_Page_Sample.pdf", "wb") as f_samp:
    sample_writer.write(f_samp)

  video_slides: list[tuple[Path, str]] = []
  caption_map = [
      ("cover", f"{len(pages_data)} Printable Pages • Ages {req.age_group}"),
      ("alphabet", "26 Different Animals A–Z Tracing"),
      ("counting", "Count Different Animals 1 to 15"),
      ("matching", "Animal Twin Matching Puzzles"),
      ("pattern", "What Comes Next? Animal Patterns"),
      ("odd_one_out", "Spot the Odd Animal Out"),
      ("coloring", "18 Bold-Line Animal Coloring Pages"),
  ]
  for k, cap in caption_map:
    if k in preview_map:
      video_slides.append((preview_map[k], cap))
  video_slides.append((mockup_png_path, "Instant PDF Download • Print Unlimited"))

  _build_promo_video_sync(
      job_dir / "promo_preview_video.mp4",
      video_slides,
      palette,
      book_title,
  )

  return full_pdf_name


# --- ASYNC ORCHESTRATION PIPELINE ---
async def run_dynamic_book_pipeline(job_id: str, req: DynamicBookRequest):
  theme_slug = re.sub(r"[^a-z0-9]+", "_", req.theme.lower()).strip("_")
  job_dir = OUTPUT_ROOT / f"{theme_slug}_{job_id}"
  cache_dir = CACHE_ROOT / theme_slug
  job_dir.mkdir(parents=True, exist_ok=True)
  cache_dir.mkdir(parents=True, exist_ok=True)

  try:
    JOBS[job_id]["status"] = "ai_planning_45_distinct_animals"
    blueprint = await asyncio.to_thread(
        _ai_generate_animal_blueprint_sync, req, cache_dir
    )

    # Calculate page counts to hit exact req.total_pages
    remaining = max(10, req.total_pages - 29)
    n_coloring = max(4, round(remaining * 0.26))
    n_counting = max(3, round(remaining * 0.21))
    n_matching = max(1, round(remaining * 0.14))
    n_pattern = max(1, round(remaining * 0.14))
    n_odd = max(1, round(remaining * 0.14))
    n_paths = max(
        1, remaining - (n_coloring + n_counting + n_matching + n_pattern + n_odd)
    )

    all_upper = list(string.ascii_uppercase)
    alpha_map = {
        x["letter"].upper(): x["animal"] for x in blueprint.get("alphabets", [])
    }
    alpha_animals = [
        (ltr, alpha_map.get(ltr, f"{req.theme} {ltr}")) for ltr in all_upper
    ]

    counting_animals = list(blueprint.get("counting_animals", []))
    while len(counting_animals) < n_counting:
      counting_animals.append(
          alpha_animals[len(counting_animals) % 26][1]
      )
    counting_animals = counting_animals[:n_counting]

    coloring_animals = list(blueprint.get("coloring_animals", []))
    while len(coloring_animals) < n_coloring:
      coloring_animals.append(
          f"Cute {alpha_animals[len(coloring_animals) % 26][1]}"
      )
    coloring_animals = coloring_animals[:n_coloring]

    # Build image generation tasks for every unique animal + cover
    tasks: list[tuple[str, Path, int, str]] = []

    sample_cast = ", ".join([a for _, a in alpha_animals[:5]])
    cover_prompt = (
        f"Colorful children's storybook cover illustration featuring cute baby"
        f" {req.theme} animals ({sample_cast}) smiling together in a cheerful"
        f" scenic landscape, {req.art_style_prompt}, vibrant colors, no text,"
        " no letters"
    )
    tasks.append((cover_prompt, cache_dir / "cover.png", 1001, "cover"))

    for i, (ltr, animal_name) in enumerate(alpha_animals):
      p_str = (
          f"Single cute baby {animal_name} ({req.theme}), {req.art_style_prompt},"
          " centered full body, isolated on pure solid white background, no"
          " text, no words, no letters"
      )
      tasks.append((p_str, cache_dir / f"alpha_{ltr}.png", 2000 + i, "sticker"))

    for i, animal_name in enumerate(counting_animals):
      p_str = (
          f"Single cute smiling {animal_name} ({req.theme}),"
          f" {req.art_style_prompt}, centered full body, isolated on pure"
          " solid white background, no text, no numbers"
      )
      tasks.append((p_str, cache_dir / f"count_{i}.png", 3000 + i, "sticker"))

    for i, animal_name in enumerate(coloring_animals):
      p_str = (
          f"Kids coloring book page of a cute {animal_name} ({req.theme}), very"
          " thick bold clean black ink outlines only, pure white background,"
          " zero shading, zero gray tones, large simple shapes for toddlers,"
          " centered, no text"
      )
      tasks.append(
          (p_str, cache_dir / f"coloring_{i}.png", 4000 + i, "coloring")
      )

    # Generate all real PNG animal illustrations in parallel batches
    total_imgs = len(tasks)
    JOBS[job_id]["status"] = f"generating_real_animal_pngs (0/{total_imgs})"

    def _run_batch_pngs():
      completed_count = 0
      with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_generate_animal_png_sync, pr, path, sd, md)
            for pr, path, sd, md in tasks
        ]
        for fut in futures:
          fut.result()
          completed_count += 1
          JOBS[job_id]["status"] = (
              f"generating_real_animal_pngs ({completed_count}/{total_imgs})"
          )

    await asyncio.to_thread(_run_batch_pngs)

    cover_uri = (cache_dir / "cover.png").as_uri()
    alpha_uris = {
        ltr: (cache_dir / f"alpha_{ltr}.png").as_uri() for ltr in all_upper
    }
    count_uris = [
        (cache_dir / f"count_{i}.png").as_uri() for i in range(n_counting)
    ]
    coloring_uris = [
        (cache_dir / f"coloring_{i}.png").as_uri() for i in range(n_coloring)
    ]
    all_sticker_uris = list(alpha_uris.values()) + count_uris

    # Assemble 100 pages with different animals on every page
    pages_data: list[dict] = [
        {"kind": "cover", "cover_uri": cover_uri},
        {"kind": "welcome", "animal_uri": alpha_uris["A"]},
    ]

    for i, (ltr, animal_name) in enumerate(alpha_animals):
      distractors = random.sample([l for l in all_upper if l != ltr], 5)
      hunt_row = distractors + [ltr, ltr]
      random.shuffle(hunt_row)
      pages_data.append({
          "kind": "alphabet",
          "letter": ltr,
          "animal": animal_name,
          "hunt": hunt_row,
          "animal_uri": alpha_uris[ltr],
      })

    for n in range(1, n_counting + 1):
      pages_data.append({
          "kind": "counting",
          "count_val": n,
          "animal_label": counting_animals[n - 1],
          "animal_uri": count_uris[n - 1],
          "icon_px": 54 if n <= 10 else 44,
      })

    for m_i in range(n_matching):
      chosen = random.sample(all_sticker_uris, 4)
      right_side = list(chosen)
      while right_side == chosen:
        random.shuffle(right_side)
      pages_data.append({
          "kind": "matching",
          "idx": m_i + 1,
          "pairs": [{"left": l, "right": r} for l, r in zip(chosen, right_side)],
      })

    for p_i in range(n_pattern):
      a_u, b_u, c_u = random.sample(all_sticker_uris, 3)
      pages_data.append({
          "kind": "pattern",
          "idx": p_i + 1,
          "sequences": [
              [a_u, b_u, a_u, b_u, a_u],
              [a_u, a_u, b_u, a_u, a_u],
              [a_u, b_u, c_u, a_u, b_u],
              [b_u, a_u, b_u, a_u, b_u],
          ],
      })

    for o_i in range(n_odd):
      rows = []
      for r in range(2):
        pair_u = random.sample(all_sticker_uris, 2)
        row_items = [pair_u[0], pair_u[0], pair_u[0], pair_u[1]]
        random.shuffle(row_items)
        rows.append(row_items)
      pages_data.append({"kind": "odd_one_out", "idx": o_i + 1, "rows": rows})

    for path_i in range(n_paths):
      trail_animals = random.sample(all_sticker_uris, 4)
      pages_data.append({
          "kind": "paths",
          "idx": path_i + 1,
          "trails": [
              {"animal_uri": trail_animals[r], "style": (path_i + r) % 3}
              for r in range(4)
          ],
      })

    for idx, animal_name in enumerate(coloring_animals):
      pages_data.append({
          "kind": "coloring",
          "subject": animal_name.upper(),
          "coloring_uri": coloring_uris[idx],
      })

    pages_data.append(
        {"kind": "certificate", "animal_uri": alpha_uris["Z"]}
    )

    full_pdf_name = await asyncio.to_thread(
        _render_individual_pdfs_and_merge_sync,
        pages_data,
        blueprint,
        req,
        job_dir,
        job_id,
    )

    JOBS[job_id]["status"] = "completed"
    JOBS[job_id]["output_dir"] = str(job_dir)
    JOBS[job_id]["individual_pages_dir"] = str(job_dir / "pages")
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


# --- FASTAPI ENDPOINTS ---
@app.post("/generate-book")
async def create_dynamic_book(
    req: DynamicBookRequest, background_tasks: BackgroundTasks
):
  job_id = uuid.uuid4().hex[:8]
  JOBS[job_id] = {
      "job_id": job_id,
      "theme": req.theme,
      "total_pages": req.total_pages,
      "status": "queued",
  }
  background_tasks.add_task(run_dynamic_book_pipeline, job_id, req)
  return {
      "message": (
          f"Generating '{req.theme}' workbook with 45 different animal PNGs"
          f" ({req.total_pages} A4 pages + merged PDF + promo video)."
      ),
      "job_id": job_id,
      "check_status_url": f"/status/{job_id}",
  }


@app.get("/status/{job_id}")
async def get_status(job_id: str):
  if job_id not in JOBS:
    raise HTTPException(status_code=404, detail="Job ID not found")
  return JOBS[job_id]


@app.get("/download/{job_id}/{filename}")
async def download_file(job_id: str, filename: str):
  job = JOBS.get(job_id)
  if not job or job.get("status") != "completed":
    raise HTTPException(
        status_code=400, detail="Job not completed or not found"
    )
  file_path = Path(job["output_dir"]) / filename
  if not file_path.exists():
    raise HTTPException(status_code=404, detail="File not found")
  return FileResponse(path=file_path, filename=filename)


if __name__ == "__main__":
  uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)