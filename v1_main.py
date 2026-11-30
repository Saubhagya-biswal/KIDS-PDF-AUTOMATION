import asyncio
import json
import os
from pathlib import Path
import random
import string
import time
import traceback
import uuid
import xml.etree.ElementTree as ET

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from jinja2 import Template
from PIL import Image
from playwright.sync_api import sync_playwright
from pydantic import BaseModel
from pypdf import PdfReader, PdfWriter
from starlette.middleware.cors import CORSMiddleware
import uvicorn

# --- CONFIGURATION ---
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
  raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=API_KEY)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = BASE_DIR / "outputs"
CACHE_ROOT = OUTPUT_ROOT / "cache_v2"
OUTPUT_ROOT.mkdir(exist_ok=True)
CACHE_ROOT.mkdir(exist_ok=True)

# --- FASTAPI APP & CORS ---
app = FastAPI(title="Kids 100-Page Activity Book Automation API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, dict] = {}
_CACHED_MODELS: list[str] = []


class BookRequest(BaseModel):
  theme: str = "Christmas"
  age_group: str = "3-5"
  primary_color: str = "#C81E1E"
  secondary_color: str = "#15803D"
  accent_color: str = "#F59E0B"


# --- MODEL DISCOVERY & RETRY HELPERS ---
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


def _call_text_json_sync(prompt: str) -> dict:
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
        print(
            f"Text model {model_name} busy (attempt {attempt + 1}/5), retrying"
            f" in {wait_sec}s..."
        )
        time.sleep(wait_sec)
        continue
      print(f"Text model {model_name} error: {e}")

  raise RuntimeError(f"All text model attempts failed: {last_err}")


# --- STRICT XML-VALIDATED INLINE SVG HELPERS ---
def _validate_and_clean_svg(
    raw_svg: str, default_viewbox: str = "0 0 600 500"
) -> str | None:
  if not raw_svg or "<svg" not in raw_svg or "</svg>" not in raw_svg:
    return None
  start = raw_svg.find("<svg")
  end = raw_svg.rfind("</svg>") + len("</svg>")
  svg = raw_svg[start:end].strip()

  # Ensure valid XML namespace & viewBox, and strip fixed pixel widths so CSS scales cleanly
  open_tag = svg.split(">", 1)[0]
  if "xmlns=" not in open_tag:
    svg = svg.replace("<svg", '<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)"', 1)
  if "viewBox=" not in open_tag:
    svg = svg.replace("<svg", f'<svg viewBox="{default_viewbox}"', 1)

  try:
    root = ET.fromstring(svg)
    # Require at least 4 drawn shapes so empty boxes are rejected
    if len(list(root.iter())) < 5:
      return None
    return svg
  except ET.ParseError:
    return None


def _builtin_cover_svg(p_color: str, s_color: str, a_color: str) -> str:
  # Multi-character festive storybook cover scene (Santa, Tree, Snowman, Gifts, Stars)
  return f"""
  <svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 680 420" style="width:100%; height:100%;">
    <defs>
      <radialGradient id="skyGlow" cx="50%" cy="45%" r="55%">
        <stop offset="0%" stop-color="#FFFBEB"/>
        <stop offset="100%" stop-color="#FEF3C7"/>
      </radialGradient>
    </defs>
    <rect x="10" y="10" width="660" height="400" rx="28" fill="url(#skyGlow)" stroke="{a_color}" stroke-width="6"/>
    <!-- Snow ground -->
    <path d="M 10 330 Q 180 300 340 330 T 670 325 L 670 382 Q 670 410 642 410 L 38 410 Q 10 410 10 382 Z" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="4"/>
    <!-- Decorative Stars & Snowflakes -->
    <circle cx="80" cy="75" r="7" fill="{a_color}"/><circle cx="595" cy="80" r="8" fill="{a_color}"/>
    <circle cx="145" cy="55" r="5" fill="#93C5FD"/><circle cx="520" cy="60" r="6" fill="#93C5FD"/>
    <circle cx="240" cy="70" r="5" fill="#93C5FD"/><circle cx="445" cy="65" r="5" fill="#93C5FD"/>

    <!-- Center Decorated Holiday Tree -->
    <polygon points="340,48 255,165 295,165 225,260 275,260 205,345 475,345 405,260 455,260 385,165 425,165" fill="{s_color}" stroke="#0F172A" stroke-width="6" stroke-linejoin="round"/>
    <rect x="318" y="345" width="44" height="42" rx="6" fill="#92400E" stroke="#0F172A" stroke-width="5"/>
    <polygon points="340,18 350,42 376,42 355,57 363,82 340,67 317,82 325,57 304,42 330,42" fill="#FACC15" stroke="#0F172A" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="315" cy="145" r="11" fill="{p_color}" stroke="#0F172A" stroke-width="3"/>
    <circle cx="365" cy="185" r="11" fill="#3B82F6" stroke="#0F172A" stroke-width="3"/>
    <circle cx="290" cy="235" r="12" fill="#FACC15" stroke="#0F172A" stroke-width="3"/>
    <circle cx="385" cy="245" r="12" fill="{p_color}" stroke="#0F172A" stroke-width="3"/>
    <circle cx="265" cy="310" r="13" fill="#EC4899" stroke="#0F172A" stroke-width="3"/>
    <circle cx="410" cy="310" r="13" fill="#3B82F6" stroke="#0F172A" stroke-width="3"/>

    <!-- Left Cute Cheerful Santa Character -->
    <circle cx="135" cy="285" r="58" fill="{p_color}" stroke="#0F172A" stroke-width="6"/>
    <rect x="78" y="280" width="114" height="16" fill="#0F172A"/>
    <rect x="123" y="276" width="24" height="24" rx="4" fill="#FACC15" stroke="#0F172A" stroke-width="4"/>
    <circle cx="135" cy="205" r="44" fill="#FDBA74" stroke="#0F172A" stroke-width="6"/>
    <path d="M 92 212 Q 135 278 178 212 Q 158 228 135 222 Q 112 228 92 212 Z" fill="#FFFFFF" stroke="#0F172A" stroke-width="5"/>
    <circle cx="120" cy="196" r="5" fill="#0F172A"/><circle cx="150" cy="196" r="5" fill="#0F172A"/>
    <circle cx="135" cy="208" r="7" fill="{p_color}"/>
    <path d="M 92 182 Q 135 110 185 178 Z" fill="{p_color}" stroke="#0F172A" stroke-width="6" stroke-linejoin="round"/>
    <rect x="86" y="174" width="98" height="18" rx="9" fill="#FFFFFF" stroke="#0F172A" stroke-width="5"/>
    <circle cx="190" cy="178" r="13" fill="#FFFFFF" stroke="#0F172A" stroke-width="5"/>

    <!-- Right Cute Smiling Snowman -->
    <circle cx="545" cy="305" r="54" fill="#FFFFFF" stroke="#0F172A" stroke-width="6"/>
    <circle cx="545" cy="222" r="40" fill="#FFFFFF" stroke="#0F172A" stroke-width="6"/>
    <path d="M 508 254 Q 545 268 582 254" stroke="{p_color}" stroke-width="14" stroke-linecap="round" fill="none"/>
    <rect x="515" y="158" width="60" height="26" rx="4" fill="#1E293B" stroke="#0F172A" stroke-width="5"/>
    <line x1="500" y1="184" x2="590" y2="184" stroke="#0F172A" stroke-width="7" stroke-linecap="round"/>
    <circle cx="532" cy="214" r="5" fill="#0F172A"/><circle cx="558" cy="214" r="5" fill="#0F172A"/>
    <polygon points="545,222 575,229 545,235" fill="#F97316" stroke="#0F172A" stroke-width="3"/>
    <circle cx="545" cy="292" r="5" fill="#0F172A"/><circle cx="545" cy="316" r="5" fill="#0F172A"/>

    <!-- Wrapped Gift Boxes -->
    <rect x="215" y="340" width="52" height="46" rx="6" fill="#3B82F6" stroke="#0F172A" stroke-width="5"/>
    <line x1="241" y1="340" x2="241" y2="386" stroke="#FACC15" stroke-width="7"/>
    <rect x="415" y="342" width="50" height="44" rx="6" fill="{p_color}" stroke="#0F172A" stroke-width="5"/>
    <line x1="440" y1="342" x2="440" y2="386" stroke="#FFFFFF" stroke-width="7"/>
  </svg>
  """


def _builtin_coloring_svgs() -> list[str]:
  # Rich, multi-part toddler coloring illustrations (thick black outlines, zero gray shading)
  return [
      # 1. Cheerful Santa Face
      """<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 600 500" style="width:100%;height:100%;">
        <path d="M 160 210 Q 300 40 460 205 Z" fill="#FFFFFF" stroke="#000" stroke-width="9" stroke-linejoin="round"/>
        <circle cx="475" cy="205" r="28" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <rect x="145" y="192" width="310" height="42" rx="20" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <circle cx="300" cy="285" r="105" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <path d="M 185 280 Q 170 430 300 455 Q 430 430 415 280 Q 360 325 300 310 Q 240 325 185 280 Z" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <circle cx="262" cy="260" r="12" fill="#000"/><circle cx="338" cy="260" r="12" fill="#000"/>
        <ellipse cx="300" cy="292" rx="22" ry="16" fill="#FFFFFF" stroke="#000" stroke-width="8"/>
        <path d="M 272 345 Q 300 375 328 345" fill="none" stroke="#000" stroke-width="8" stroke-linecap="round"/>
      </svg>""",
      # 2. Cute Reindeer
      """<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 600 500" style="width:100%;height:100%;">
        <path d="M 230 165 L 195 75 M 212 120 L 175 105 M 220 140 L 250 105" fill="none" stroke="#000" stroke-width="10" stroke-linecap="round"/>
        <path d="M 370 165 L 405 75 M 388 120 L 425 105 M 380 140 L 350 105" fill="none" stroke="#000" stroke-width="10" stroke-linecap="round"/>
        <ellipse cx="185" cy="195" rx="42" ry="22" transform="rotate(-25 185 195)" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <ellipse cx="415" cy="195" rx="42" ry="22" transform="rotate(25 415 195)" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <ellipse cx="300" cy="285" rx="115" ry="130" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <ellipse cx="300" cy="335" rx="75" ry="62" fill="#FFFFFF" stroke="#000" stroke-width="8"/>
        <circle cx="255" cy="245" r="13" fill="#000"/><circle cx="345" cy="245" r="13" fill="#000"/>
        <ellipse cx="300" cy="308" rx="28" ry="22" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <path d="M 268 355 Q 300 385 332 355" fill="none" stroke="#000" stroke-width="8" stroke-linecap="round"/>
      </svg>""",
      # 3. Decorated Holiday Tree
      """<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 600 500" style="width:100%;height:100%;">
        <polygon points="300,25 316,62 356,62 324,85 336,122 300,98 264,122 276,85 244,62 284,62" fill="#FFFFFF" stroke="#000" stroke-width="8" stroke-linejoin="round"/>
        <polygon points="300,95 195,225 245,225 160,335 220,335 135,425 465,425 380,335 440,335 355,225 405,225" fill="#FFFFFF" stroke="#000" stroke-width="9" stroke-linejoin="round"/>
        <rect x="265" y="425" width="70" height="55" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <circle cx="275" cy="195" r="18" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
        <circle cx="330" cy="210" r="18" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
        <circle cx="245" cy="295" r="20" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
        <circle cx="350" cy="305" r="20" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
        <circle cx="220" cy="385" r="22" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
        <circle cx="300" cy="375" r="22" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
        <circle cx="380" cy="385" r="22" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
      </svg>""",
      # 4. Smiling Gingerbread Man
      """<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 600 500" style="width:100%;height:100%;">
        <circle cx="300" cy="130" r="78" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <path d="M 225 195 L 115 215 Q 90 235 115 265 L 215 265 L 205 435 Q 230 465 265 445 L 300 355 L 335 445 Q 370 465 395 435 L 385 265 L 485 265 Q 510 235 485 215 L 375 195 Z" fill="#FFFFFF" stroke="#000" stroke-width="9" stroke-linejoin="round"/>
        <circle cx="275" cy="115" r="11" fill="#000"/><circle cx="325" cy="115" r="11" fill="#000"/>
        <path d="M 272 152 Q 300 180 328 152" fill="none" stroke="#000" stroke-width="8" stroke-linecap="round"/>
        <circle cx="300" cy="245" r="16" fill="#FFFFFF" stroke="#000" stroke-width="8"/>
        <circle cx="300" cy="300" r="16" fill="#FFFFFF" stroke="#000" stroke-width="8"/>
      </svg>""",
      # 5. Jolly Snowman
      """<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 600 500" style="width:100%;height:100%;">
        <circle cx="300" cy="355" r="115" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <circle cx="300" cy="195" r="78" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <rect x="242" y="65" width="116" height="58" rx="6" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <line x1="210" y1="123" x2="390" y2="123" stroke="#000" stroke-width="10" stroke-linecap="round"/>
        <circle cx="275" cy="178" r="10" fill="#000"/><circle cx="325" cy="178" r="10" fill="#000"/>
        <polygon points="300,192 365,205 300,216" fill="#FFFFFF" stroke="#000" stroke-width="8" stroke-linejoin="round"/>
        <path d="M 240 258 Q 300 282 360 258" fill="none" stroke="#000" stroke-width="14" stroke-linecap="round"/>
        <circle cx="300" cy="325" r="12" fill="#000"/><circle cx="300" cy="368" r="12" fill="#000"/><circle cx="300" cy="410" r="12" fill="#000"/>
        <line x1="185" y1="320" x2="105" y2="265" stroke="#000" stroke-width="9" stroke-linecap="round"/>
        <line x1="415" y1="320" x2="495" y2="265" stroke="#000" stroke-width="9" stroke-linecap="round"/>
      </svg>""",
      # 6. Toy Train Engine
      """<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="0 0 600 500" style="width:100%;height:100%;">
        <rect x="115" y="135" width="155" height="225" rx="12" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <rect x="95" y="110" width="195" height="30" rx="10" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <rect x="145" y="165" width="95" height="75" rx="8" fill="#FFFFFF" stroke="#000" stroke-width="8"/>
        <rect x="270" y="215" width="205" height="145" rx="14" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <polygon points="385,215 365,145 435,145 415,215" fill="#FFFFFF" stroke="#000" stroke-width="8"/>
        <circle cx="190" cy="395" r="55" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <circle cx="190" cy="395" r="22" fill="#FFFFFF" stroke="#000" stroke-width="7"/>
        <circle cx="330" cy="405" r="45" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
        <circle cx="435" cy="405" r="45" fill="#FFFFFF" stroke="#000" stroke-width="9"/>
      </svg>""",
  ]


# --- SMALL THEMED ICON GENERATOR FOR COUNTING, MATCHING & PATTERNS ---
def _mini_icon_svg(icon_type: str, color: str, size: int = 54) -> str:
  icons = {
      "ornament": (
          f'<svg width="{size}" height="{size}" viewBox="0 0 60 60"><rect'
          ' x="23" y="4" width="14" height="10" rx="2" fill="#FACC15"'
          ' stroke="#0F172A" stroke-width="3"/><circle cx="30" cy="35" r="20"'
          f' fill="{color}" stroke="#0F172A" stroke-width="3"/><path d="M 13'
          ' 32 Q 30 40 47 32" stroke="#FFF" stroke-width="3" fill="none"/></svg>'
      ),
      "star": (
          f'<svg width="{size}" height="{size}" viewBox="0 0 60 60"><polygon'
          ' points="30,5 37,21 55,22 41,34 45,52 30,42 15,52 19,34 5,22 23,21"'
          f' fill="{color}" stroke="#0F172A" stroke-width="3"'
          ' stroke-linejoin="round"/></svg>'
      ),
      "tree": (
          f'<svg width="{size}" height="{size}" viewBox="0 0 60 60"><polygon'
          ' points="30,6 14,28 22,28 10,46 50,46 38,28 46,28"'
          f' fill="{color}" stroke="#0F172A" stroke-width="3"'
          ' stroke-linejoin="round"/><rect x="25" y="46" width="10" height="9"'
          ' fill="#92400E" stroke="#0F172A" stroke-width="2.5"/></svg>'
      ),
      "gift": (
          f'<svg width="{size}" height="{size}" viewBox="0 0 60 60"><rect'
          f' x="10" y="20" width="40" height="32" rx="4" fill="{color}"'
          ' stroke="#0F172A" stroke-width="3"/><line x1="30" y1="20" x2="30"'
          ' y2="52" stroke="#FACC15" stroke-width="5"/><ellipse cx="23" cy="14"'
          ' rx="8" ry="5" fill="#FACC15" stroke="#0F172A"'
          ' stroke-width="2.5"/><ellipse cx="37" cy="14" rx="8" ry="5"'
          ' fill="#FACC15" stroke="#0F172A" stroke-width="2.5"/></svg>'
      ),
      "snowman": (
          f'<svg width="{size}" height="{size}" viewBox="0 0 60 60"><circle'
          ' cx="30" cy="40" r="15" fill="#FFF" stroke="#0F172A"'
          ' stroke-width="3"/><circle cx="30" cy="20" r="11" fill="#FFF"'
          ' stroke="#0F172A" stroke-width="3"/><rect x="21" y="5" width="18"'
          f' height="7" fill="{color}" stroke="#0F172A"'
          ' stroke-width="2.5"/><circle cx="27" cy="18" r="2"'
          ' fill="#0F172A"/><circle cx="33" cy="18" r="2"'
          ' fill="#0F172A"/></svg>'
      ),
      "bell": (
          f'<svg width="{size}" height="{size}" viewBox="0 0 60 60"><path d="M'
          ' 30 10 C 18 10 14 22 14 36 L 9 43 L 51 43 L 46 36 C 46 22 42 10 30'
          f' 10 Z" fill="{color}" stroke="#0F172A" stroke-width="3"'
          ' stroke-linejoin="round"/><circle cx="30" cy="47" r="5"'
          ' fill="#F97316" stroke="#0F172A" stroke-width="2.5"/></svg>'
      ),
  }
  return icons.get(icon_type, icons["ornament"])


# --- AI PLAN & INLINE SVG ILLUSTRATION GENERATOR ---
def _generate_theme_plan_sync(
    theme: str, age_group: str, cache_dir: Path
) -> dict:
  plan_cache = cache_dir / "plan.json"
  if plan_cache.exists():
    try:
      cached = json.loads(plan_cache.read_text(encoding="utf-8"))
      if (
          len(cached.get("alphabets", [])) >= 26
          and len(cached.get("coloring_subjects", [])) >= 18
      ):
        return cached
    except Exception:
      pass

  prompt = f"""
    Create a structured JSON plan for a 100-page '{theme}' preschool activity workbook (ages {age_group}).
    Return strictly valid JSON with these exact keys:
    1. "alphabets": Array of 26 objects [{{"letter": "A", "word": "ThemeWordStartingWithA"}}, ... up to Z].
    2. "coloring_subjects": Array of 18 simple cute {theme}-related objects or characters (1-2 words each, max 13 characters) for toddler coloring pages.
    """
  plan = _call_text_json_sync(prompt)
  if (
      len(plan.get("alphabets", [])) >= 26
      and len(plan.get("coloring_subjects", [])) >= 18
  ):
    plan_cache.write_text(json.dumps(plan, indent=2), encoding="utf-8")
  return plan


def _generate_coloring_svgs_batch_sync(
    theme: str,
    subjects_batch: list[tuple[int, str]],
    cache_dir: Path,
) -> dict[int, str]:
  results: dict[int, str] = {}
  missing: list[tuple[int, str]] = []
  fallbacks = _builtin_coloring_svgs()

  for idx, subj in subjects_batch:
    cached_file = cache_dir / f"item_{idx}.svg"
    if cached_file.exists():
      valid = _validate_and_clean_svg(
          cached_file.read_text(encoding="utf-8"), "0 0 600 500"
      )
      if valid:
        results[idx] = valid
        continue
    missing.append((idx, subj))

  if not missing:
    return results

  items_list_str = json.dumps(
      [{"id": idx, "subject": subj} for idx, subj in missing]
  )
  prompt = f"""
    You are a children's coloring book vector illustrator. Create cute, recognizable black-and-white coloring page SVG drawings for 3-5 year old toddlers for these '{theme}' subjects:
    {items_list_str}

    Return strictly valid JSON with key "illustrations", an array of objects:
    {{"id": <number>, "svg": "<svg xmlns='[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)' viewBox='0 0 600 500'>...</svg>"}}

    Drawing rules:
    - Use 12 to 22 clean SVG primitives (<circle>, <ellipse>, <rect>, <polygon>, <path>) so each character or object is super cute and recognizable.
    - Bold black outlines only: stroke="#000000" stroke-width="8" stroke-linecap="round" stroke-linejoin="round".
    - Use fill="#FFFFFF" for large body/object shapes; fill="#000000" only for small eyes or buttons.
    - Center inside viewBox="0 0 600 500" (coordinates x: 80..520, y: 40..460).
    - Strictly NO <text> tags, NO unescaped '&', NO gray shading.
    """

  try:
    data = _call_text_json_sync(prompt)
    svg_map = {
        int(item["id"]): item.get("svg", "")
        for item in data.get("illustrations", [])
        if "id" in item
    }
    for idx, _ in missing:
      cleaned = _validate_and_clean_svg(svg_map.get(idx, ""), "0 0 600 500")
      if cleaned:
        (cache_dir / f"item_{idx}.svg").write_text(cleaned, encoding="utf-8")
        results[idx] = cleaned
      else:
        results[idx] = fallbacks[idx % len(fallbacks)]
  except Exception as e:
    print(f"Batch SVG fallback triggered: {e}")
    for idx, _ in missing:
      results[idx] = fallbacks[idx % len(fallbacks)]

  return results


# --- COMMERCIAL HTML TEMPLATE (EXACT 100 PAGES + FANNED STORE MOCKUP) ---
# Page count: 1 (Cover) + 1 (Belongs To) + 26 (A-Z) + 15 (Counting) + 10 (Matching) + 10 (Patterns) + 10 (Odd-One-Out) + 8 (Paths) + 18 (Coloring) + 1 (Certificate) = 100 PAGES
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="[https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Codystar&family=Fredoka:wght@500;600;700&display=swap](https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Codystar&family=Fredoka:wght@500;600;700&display=swap)" rel="stylesheet">
<style>
  @page { size: A4; margin: 0; }
  body { margin: 0; font-family: 'Fredoka', sans-serif; color: #1E293B; background: #fff; }
  .page {
    width: 210mm; height: 297mm; padding: 12mm; box-sizing: border-box;
    page-break-after: always; display: flex; flex-direction: column;
    justify-content: space-between; position: relative; overflow: hidden;
    background: #FFFFFF;
  }
  .page:last-child { page-break-after: auto; }
  .inner-frame {
    width: 100%; height: 100%; border: 4px solid {{ p_color }}; border-radius: 22px;
    padding: 10mm; box-sizing: border-box; display: flex; flex-direction: column;
    justify-content: space-between; position: relative; background: #FFFDFB;
  }
  .top-banner {
    background: linear-gradient(135deg, {{ p_color }}, {{ s_color }});
    color: #fff; border-radius: 16px; padding: 10px 18px;
    display: flex; justify-content: space-between; align-items: center;
    box-shadow: 0 4px 10px rgba(0,0,0,0.08);
  }
  .banner-title { font-family: 'Bubblegum Sans', cursive; font-size: 22pt; letter-spacing: 0.5px; }
  .banner-pill { background: #FFF; color: {{ p_color }}; font-weight: 700; padding: 4px 14px; border-radius: 20px; font-size: 11pt; }
  .instruction { text-align: center; font-size: 13.5pt; color: #334155; font-weight: 600; margin: 4px 0; }
  .trace-line {
    font-family: 'Codystar', cursive; font-size: 46pt; letter-spacing: 12px;
    text-align: center; border-bottom: 2px dashed #94A3B8; padding: 6px 0; color: #000;
    white-space: nowrap;
  }
  .bubble-letter {
    font-family: 'Bubblegum Sans', cursive; font-size: 86pt; line-height: 1;
    color: #FFF; -webkit-text-stroke: 4px {{ p_color }};
    text-shadow: 4px 4px 0px {{ a_color }};
  }
  .card-box {
    border: 3px solid {{ s_color }}; border-radius: 16px; padding: 10px 14px;
    background: #F8FAFC; text-align: center;
  }
  .hunt-letter {
    display: inline-block; width: 42px; height: 42px; line-height: 42px;
    border: 2.5px solid {{ p_color }}; border-radius: 50%; margin: 0 5px;
    font-size: 19pt; font-weight: 700; background: #fff; color: #1E293B;
  }
  .count-stage {
    background: #FFF; border: 3px dashed {{ a_color }}; border-radius: 18px;
    padding: 12px; display: flex; flex-wrap: wrap; justify-content: center; gap: 10px;
    min-height: 58mm; align-items: center;
  }
  .ten-frame { display: grid; grid-template-columns: repeat(10, 1fr); gap: 5px; max-width: 165mm; margin: 0 auto; }
  .tf-cell { height: 14mm; border: 2.5px solid {{ s_color }}; border-radius: 6px; background: #fff; }
  .match-row { display: flex; justify-content: space-between; align-items: center; padding: 6px 22mm; }
  .match-card {
    width: 72px; height: 72px; border: 3px solid {{ p_color }}; border-radius: 16px;
    display: flex; align-items: center; justify-content: center; background: #fff;
  }
  .anchor-dot { width: 16px; height: 16px; border-radius: 50%; background: {{ s_color }}; }
  .pattern-row {
    display: flex; justify-content: space-around; align-items: center;
    background: #fff; border: 2.5px solid #E2E8F0; border-radius: 16px; padding: 12px 16px; margin: 6px 0;
  }
  .mystery-box {
    width: 62px; height: 62px; border: 3px dashed {{ p_color }}; border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 26pt; font-weight: 700; color: {{ p_color }}; background: #FEF2F2;
  }
  .odd-row { display: flex; justify-content: space-around; align-items: center; margin: 12mm 0; }
  .odd-card {
    padding: 14px; border: 3px solid #E2E8F0; border-radius: 18px; background: #fff;
  }
  .coloring-stage {
    width: 158mm; height: 175mm; margin: 0 auto; display: flex;
    align-items: center; justify-content: center; background: #fff;
  }
  .coloring-stage svg { width: 100%; height: 100%; }
  .footer { text-align: center; font-size: 9.5pt; color: #64748B; font-weight: 600; }
</style>
</head>
<body>

  <!-- PAGE 1: COMMERCIAL BOOKSTORE COVER -->
  <div class="page" style="background: linear-gradient(160deg, {{ p_color }} 0%, #991B1B 50%, {{ s_color }} 100%); padding: 11mm;">
    <div style="width:100%; height:100%; border: 6px dashed #FACC15; border-radius: 26px; background: rgba(255,253,249,0.97); padding: 10mm; box-sizing: border-box; display:flex; flex-direction:column; justify-content:space-between; text-align:center; position:relative;">

      <!-- Gold Starburst Badge -->
      <div style="position:absolute; top:14mm; right:10mm; width:34mm; height:34mm; background:{{ a_color }}; color:#fff; border-radius:50%; border:4px solid #fff; box-shadow:0 6px 15px rgba(0,0,0,0.2); display:flex; flex-direction:column; justify-content:center; align-items:center; transform:rotate(12deg);">
        <span style="font-size:21pt; font-weight:700; line-height:1;">100</span>
        <span style="font-size:9pt; font-weight:700; letter-spacing:1px;">PAGES</span>
      </div>

      <div>
        <span style="background:{{ s_color }}; color:#fff; padding:6px 20px; border-radius:24px; font-size:12pt; font-weight:700; letter-spacing:1.5px;">
          AGES {{ age_group }} • TODDLER & PRESCHOOL EDITION
        </span>
        <h1 style="font-family:'Bubblegum Sans', cursive; font-size:42pt; color:{{ p_color }}; margin: 5mm 0 2mm 0; line-height:1.05; text-shadow: 3px 3px 0px #FDE68A;">
          {{ theme.upper() }}<br>ACTIVITY WORKBOOK
        </h1>
        <p style="font-size:14pt; color:{{ s_color }}; font-weight:700; margin:0;">
          A–Z Tracing • Counting • Matching • Patterns • Logic & Coloring
        </p>
      </div>

      <!-- Inline Multi-Character Cover Illustration (Never Breaks) -->
      <div style="width:166mm; height:105mm; margin: 2mm auto;">
        {{ cover_svg | safe }}
      </div>

      <!-- Feature Highlights Strip -->
      <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; margin: 2mm 0;">
        <div style="background:#FEF2F2; border:2px solid {{ p_color }}; border-radius:12px; padding:8px; font-size:11pt; font-weight:700; color:{{ p_color }};">✏️ Early Handwriting</div>
        <div style="background:#F0FDF4; border:2px solid {{ s_color }}; border-radius:12px; padding:8px; font-size:11pt; font-weight:700; color:{{ s_color }};">🔢 Counting & Logic</div>
        <div style="background:#FFFBEB; border:2px solid {{ a_color }}; border-radius:12px; padding:8px; font-size:11pt; font-weight:700; color:#B45309;">🎨 Bold Coloring Art</div>
      </div>

      <div style="background:{{ s_color }}; color:#fff; padding:11px; border-radius:14px; font-size:13pt; font-weight:700; letter-spacing:0.5px;">
        Instant Printable A4 PDF • Print Unlimited Copies for Home or Classroom
      </div>
    </div>
  </div>

  <!-- PAGE 2: THIS BOOK BELONGS TO -->
  <div class="page">
    <div class="inner-frame" style="text-align:center; border-color:{{ s_color }};">
      <div class="top-banner">
        <span class="banner-title">Welcome Little Learner!</span>
        <span class="banner-pill">PAGE 2</span>
      </div>
      <div style="margin:auto 0;">
        <div style="margin-bottom:6mm;">{{ welcome_icon | safe }}</div>
        <h2 style="font-family:'Bubblegum Sans', cursive; font-size:30pt; color:{{ p_color }}; margin:0 0 8mm 0;">This {{ theme }} Workbook Belongs To:</h2>
        <div style="border-bottom:4px dashed {{ p_color }}; width:145mm; height:16mm; margin:0 auto 12mm auto;"></div>
        <div style="display:flex; justify-content:space-around; font-size:16pt; color:#334155; font-weight:700;">
          <div>My Age: __________</div>
          <div>Favorite Color: ______________</div>
        </div>
      </div>
      <div class="card-box" style="font-size:13pt; color:{{ s_color }}; font-weight:700;">
        Tip for Parents: Print pages individually as your child masters each skill!
      </div>
    </div>
  </div>

  <!-- PAGES 3-28: A-Z BUBBLE TRACING + LETTER HUNT (26 PAGES) -->
  {% for item in alphabets %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner">
        <span class="banner-title">{{ item.letter }} is for {{ item.word }}</span>
        <span class="banner-pill">ALPHABET {{ loop.index }}/26</span>
      </div>
      <div style="display:flex; justify-content:center; align-items:center; gap:24px; margin:2mm 0;">
        <div class="bubble-letter">{{ item.letter }} {{ item.letter.lower() }}</div>
        <div>{{ item.badge_svg | safe }}</div>
      </div>
      <div class="instruction">Trace the uppercase and lowercase letters carefully:</div>
      {% for _ in range(3) %}
      <div class="trace-line">{{ item.letter }}{{ item.letter.lower() }} {{ item.letter }}{{ item.letter.lower() }} {{ item.letter }}{{ item.letter.lower() }}</div>
      {% endfor %}
      <div class="card-box">
        <div style="font-size:13pt; margin-bottom:8px;">Letter Detective: Find and circle every <b>"{{ item.letter }}"</b>!</div>
        {% for h in item.hunt %}
        <span class="hunt-letter">{{ h }}</span>
        {% endfor %}
      </div>
      <div class="footer">{{ theme }} Preschool Activity Pack • Ages {{ age_group }}</div>
    </div>
  </div>
  {% endfor %}

  <!-- PAGES 29-43: 1-15 THEMED ICON COUNTING & TEN-FRAMES (15 PAGES) -->
  {% for c_item in counting_pages %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner">
        <span class="banner-title">Count & Color: Number {{ c_item.num }}</span>
        <span class="banner-pill">MATH {{ loop.index }}/15</span>
      </div>
      <div class="instruction">1. Point and count the {{ theme }} pictures aloud:</div>
      <div class="count-stage">
        {% for _ in range(c_item.num) %}{{ c_item.icon_svg | safe }}{% endfor %}
      </div>
      <div class="instruction">2. Color exactly <b>{{ c_item.num }}</b> boxes in the counting frame:</div>
      <div class="ten-frame">
        {% for _ in range(20) %}<div class="tf-cell"></div>{% endfor %}
      </div>
      <div class="instruction">3. Trace the number {{ c_item.num }}:</div>
      <div class="trace-line">{{ c_item.num }}  {{ c_item.num }}  {{ c_item.num }}  {{ c_item.num }}</div>
      <div class="footer">{{ theme }} Preschool Activity Pack • Ages {{ age_group }}</div>
    </div>
  </div>
  {% endfor %}

  <!-- PAGES 44-53: VISUAL LINE MATCHING PUZZLES (10 PAGES) -->
  {% for m_page in matching_pages %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner">
        <span class="banner-title">Picture Match-Up #{{ m_page.num }}</span>
        <span class="banner-pill">MATCHING {{ loop.index }}/10</span>
      </div>
      <div class="instruction">Draw a line from each picture on the left to its matching twin on the right!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:4mm 0;">
        {% for pair in m_page.rows %}
        <div class="match-row">
          <div class="match-card">{{ pair.left_svg | safe }}</div>
          <div class="anchor-dot"></div>
          <div style="width:45mm; border-bottom: 2px dotted #CBD5E1;"></div>
          <div class="anchor-dot"></div>
          <div class="match-card">{{ pair.right_svg | safe }}</div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ theme }} Preschool Activity Pack • Ages {{ age_group }}</div>
    </div>
  </div>
  {% endfor %}

  <!-- PAGES 54-63: "WHAT COMES NEXT?" PATTERN COMPLETION (10 PAGES) -->
  {% for pat in pattern_pages %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner">
        <span class="banner-title">What Comes Next? #{{ pat.num }}</span>
        <span class="banner-pill">PATTERNS {{ loop.index }}/10</span>
      </div>
      <div class="instruction">Look at each pattern row. Draw or color what belongs in the <b>?</b> box!</div>
      <div style="display:flex; flex-direction:column; justify-content:space-around; flex:1; margin:4mm 0;">
        {% for seq in pat.sequences %}
        <div class="pattern-row">
          {% for icon_html in seq %}
          <div>{{ icon_html | safe }}</div>
          {% endfor %}
          <div class="mystery-box">?</div>
        </div>
        {% endfor %}
      </div>
      <div class="footer">{{ theme }} Preschool Activity Pack • Ages {{ age_group }}</div>
    </div>
  </div>
  {% endfor %}

  <!-- PAGES 64-73: ODD-ONE-OUT VISUAL LOGIC PUZZLES (10 PAGES) -->
  {% for p in odd_one_out %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner">
        <span class="banner-title">Spot the Odd One Out #{{ p.num }}</span>
        <span class="banner-pill">LOGIC {{ loop.index }}/10</span>
      </div>
      <div class="instruction">Look closely at both rows. Circle the one picture in each row that is different!</div>
      {% for row_icons in p['rows'] %}
      <div class="odd-row">
        {% for ic in row_icons %}
        <div class="odd-card">{{ ic | safe }}</div>
        {% endfor %}
      </div>
      {% endfor %}
      <div class="card-box" style="font-size:13pt;">Bonus Challenge: Tell a grown-up <i>why</i> each circled picture is different!</div>
      <div class="footer">{{ theme }} Preschool Activity Pack • Ages {{ age_group }}</div>
    </div>
  </div>
  {% endfor %}

  <!-- PAGES 74-81: SCISSOR & PENCIL CONTROL PATHS (8 PAGES) -->
  {% for m in range(1, 9) %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner">
        <span class="banner-title">Pencil & Scissor Paths #{{ m }}</span>
        <span class="banner-pill">MOTOR SKILLS {{ m }}/8</span>
      </div>
      <div class="instruction">Trace carefully along the dotted paths—or practice cutting with safety scissors!</div>
      <svg width="100%" height="580" viewBox="0 0 600 580">
        {% for row in range(4) %}
        {% if (m + row) % 3 == 0 %}
        <path d="M 55 {{ 80 + row*130 }} L 180 {{ 35 + row*130 }} L 305 {{ 125 + row*130 }} L 430 {{ 35 + row*130 }} L 545 {{ 80 + row*130 }}"
              stroke="#334155" stroke-width="5" stroke-dasharray="12,10" fill="none" stroke-linejoin="round"/>
        {% elif (m + row) % 3 == 1 %}
        <path d="M 55 {{ 80 + row*130 }} Q 180 {{ 10 + row*130 }}, 300 {{ 80 + row*130 }} T 545 {{ 80 + row*130 }}"
              stroke="#334155" stroke-width="5" stroke-dasharray="12,10" fill="none"/>
        {% else %}
        <path d="M 55 {{ 80 + row*130 }} C 160 {{ 10 + row*130 }}, 220 {{ 150 + row*130 }}, 300 {{ 80 + row*130 }} S 440 {{ 10 + row*130 }}, 545 {{ 80 + row*130 }}"
              stroke="#334155" stroke-width="5" stroke-dasharray="12,10" fill="none"/>
        {% endif %}
        <circle cx="42" cy="{{ 80 + row*130 }}" r="18" fill="{{ p_color }}"/>
        <polygon points="560,{{ 62 + row*130 }} 566,{{ 75 + row*130 }} 580,{{ 75 + row*130 }} 569,{{ 84 + row*130 }} 573,{{ 98 + row*130 }} 560,{{ 89 + row*130 }} 547,{{ 98 + row*130 }} 551,{{ 84 + row*130 }} 540,{{ 75 + row*130 }} 554,{{ 75 + row*130 }}" fill="{{ a_color }}"/>
        {% endfor %}
      </svg>
      <div class="footer">{{ theme }} Preschool Activity Pack • Ages {{ age_group }}</div>
    </div>
  </div>
  {% endfor %}

  <!-- PAGES 82-99: FULL-PAGE COLORING + WORD TRACING (18 PAGES) -->
  {% for c in coloring_pages %}
  <div class="page">
    <div class="inner-frame">
      <div class="top-banner">
        <span class="banner-title">Color & Spell: {{ c.name }}</span>
        <span class="banner-pill">COLORING {{ loop.index }}/18</span>
      </div>
      <div class="coloring-stage">{{ c.svg | safe }}</div>
      <div class="trace-line" style="font-size:{{ '26pt' if c.name|length > 11 else '38pt' }}; letter-spacing:{{ '6px' if c.name|length > 11 else '12px' }}; border-top:2px dashed #94A3B8;">{{ c.name }}</div>
      <div class="footer">{{ theme }} Preschool Activity Pack • Ages {{ age_group }}</div>
    </div>
  </div>
  {% endfor %}

  <!-- PAGE 100: OFFICIAL COMPLETION CERTIFICATE (1 PAGE) -->
  <div class="page" style="background: linear-gradient(135deg, #FFFBEB, #FEF2F2);">
    <div class="inner-frame" style="border: 8px double {{ p_color }}; text-align:center; background:#FFFDF9;">
      <div>
        <span style="background:{{ a_color }}; color:#fff; padding:6px 20px; border-radius:20px; font-size:12pt; font-weight:700;">OFFICIAL AWARD</span>
        <h1 style="font-family:'Bubblegum Sans', cursive; font-size:38pt; color:{{ p_color }}; margin:6mm 0 2mm 0;">SUPER STAR CERTIFICATE</h1>
        <p style="font-size:15pt; color:{{ s_color }}; font-weight:700; margin:0;">Certificate of Preschool Achievement</p>
      </div>
      <div>
        <p style="font-size:15pt; color:#475569;">This certificate is proudly awarded to</p>
        <div style="border-bottom:4px solid #1E293B; width:145mm; margin:14mm auto 6mm auto; height:12mm;"></div>
        <p style="font-size:15pt; line-height:1.5;">for completing all <b>100 pages</b> of the<br><b style="color:{{ p_color }}; font-size:18pt;">{{ theme }} Preschool Activity Workbook!</b></p>
        <div style="font-size:52pt; color:{{ a_color }}; margin:8mm 0; letter-spacing:8px;">★ ★ ★ ★ ★</div>
      </div>
      <div style="display:flex; justify-content:space-around; margin-bottom:6mm; font-size:13pt; font-weight:700;">
        <div>Date: _____________________</div>
        <div>Parent / Teacher: _____________________</div>
      </div>
    </div>
  </div>

</body>
</html>
"""


# --- FANNED ETSY-STYLE STORE PROMO MOCKUP GENERATOR ---
MOCKUP_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="[https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Fredoka:wght@600;700&display=swap](https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Fredoka:wght@600;700&display=swap)" rel="stylesheet">
<style>
  body {
    margin: 0; width: 1600px; height: 2000px;
    background: linear-gradient(145deg, {{ p_color }} 0%, #7F1D1D 48%, {{ s_color }} 100%);
    font-family: 'Fredoka', sans-serif; display: flex; flex-direction: column;
    align-items: center; justify-content: space-between; padding: 65px; box-sizing: border-box;
    overflow: hidden;
  }
  .headline-card {
    background: #FFFDF9; border: 6px dashed {{ a_color }}; border-radius: 32px;
    padding: 32px 54px; text-align: center; box-shadow: 0 20px 45px rgba(0,0,0,0.3);
    width: 100%; box-sizing: border-box;
  }
  .grid-showcase {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 36px;
    width: 100%; margin: auto 0;
  }
  .sheet {
    background: #fff; padding: 12px; border-radius: 18px;
    box-shadow: 0 22px 40px rgba(0,0,0,0.38); border: 4px solid #fff;
  }
  .sheet img { width: 100%; display: block; border-radius: 10px; }
  .s1 { transform: rotate(-3deg); }
  .s2 { transform: translateY(-14px); }
  .s3 { transform: rotate(3deg); }
  .s4 { transform: rotate(2.5deg); }
  .s5 { transform: translateY(10px); }
  .s6 { transform: rotate(-2.5deg); }
  .bottom-strip {
    background: {{ a_color }}; color: #fff; font-size: 32px; font-weight: 700;
    padding: 22px 48px; border-radius: 50px; box-shadow: 0 12px 30px rgba(0,0,0,0.28);
    letter-spacing: 1px;
  }
</style>
</head>
<body>
  <div class="headline-card">
    <div style="font-size:26px; font-weight:700; color:{{ s_color }}; letter-spacing:2px;">LOOK INSIDE • INSTANT DIGITAL DOWNLOAD</div>
    <div style="font-family:'Bubblegum Sans', cursive; font-size:74px; color:{{ p_color }}; line-height:1.05; margin-top:8px;">
      100 FUN {{ theme.upper() }} WORKSHEETS
    </div>
  </div>
  <div class="grid-showcase">
    {% for u in page_uris %}
    <div class="sheet s{{ loop.index }}"><img src="{{ u }}"></div>
    {% endfor %}
  </div>
  <div class="bottom-strip">
    A–Z TRACING • COUNTING • MATCHING • PATTERNS • LOGIC • COLORING
  </div>
</body>
</html>
"""


def _render_pdf_and_store_assets_sync(
    html_uri: str,
    full_pdf_path: Path,
    job_dir: Path,
    req: BookRequest,
):
  with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 794, "height": 1123})
    page.goto(html_uri, wait_until="networkidle", timeout=120000)
    page.evaluate("document.fonts.ready")
    page.pdf(path=str(full_pdf_path), format="A4", print_background=True)

    # Screenshot Cover (Page 1) & 6 Varied Activity Pages for Etsy Mockup
    page.locator(".page").nth(0).screenshot(
        path=str(job_dir / "listing_1_main_cover.png")
    )
    showcase_indices = [2, 33, 44, 54, 64, 82]  # A-Z, Counting, Matching, Patterns, Logic, Coloring
    showcase_uris = []
    for idx in showcase_indices:
      tp = job_dir / f"prev_{idx}.png"
      page.locator(".page").nth(idx).screenshot(path=str(tp))
      showcase_uris.append(tp.as_uri())

    # Render Fanned 6-Page Etsy Store Preview Image
    mockup_html = Template(MOCKUP_TEMPLATE).render(
        theme=req.theme,
        p_color=req.primary_color,
        s_color=req.secondary_color,
        a_color=req.accent_color,
        page_uris=showcase_uris,
    )
    mockup_path = job_dir / "mockup.html"
    mockup_path.write_text(mockup_html, encoding="utf-8")

    m_page = browser.new_page(viewport={"width": 1600, "height": 2000})
    m_page.goto(mockup_path.as_uri(), wait_until="networkidle", timeout=60000)
    m_page.evaluate("document.fonts.ready")
    m_page.screenshot(path=str(job_dir / "listing_2_inside_preview.png"))
    browser.close()

  # Extract 10-Page Free Lead Magnet Sample
  reader = PdfReader(str(full_pdf_path))
  writer = PdfWriter()
  sample_indices = [0, 1, 2, 28, 43, 53, 63, 73, 81, 99]
  for idx in sample_indices:
    if idx < len(reader.pages):
      writer.add_page(reader.pages[idx])
  with open(job_dir / "Free_10_Page_Sample.pdf", "wb") as f:
    writer.write(f)


# --- ASYNC BACKGROUND PIPELINE ---
async def run_book_pipeline(job_id: str, req: BookRequest):
  theme_slug = req.theme.lower().replace(" ", "_")
  job_dir = OUTPUT_ROOT / f"{theme_slug}_{job_id}"
  assets_dir = CACHE_ROOT / theme_slug
  job_dir.mkdir(parents=True, exist_ok=True)
  assets_dir.mkdir(parents=True, exist_ok=True)

  try:
    JOBS[job_id]["status"] = "generating_plan"
    plan = await asyncio.to_thread(
        _generate_theme_plan_sync, req.theme, req.age_group, assets_dir
    )

    subjects = list(plan.get("coloring_subjects", []))[:18]
    while len(subjects) < 18:
      subjects.append(f"{req.theme} Star {len(subjects) + 1}")

    indexed_subjects = list(enumerate(subjects))
    resolved_svgs: dict[int, str] = {}
    batch_size = 9

    for start_i in range(0, len(indexed_subjects), batch_size):
      batch = indexed_subjects[start_i : start_i + batch_size]
      JOBS[job_id]["status"] = (
          f"generating_coloring_illustrations ({start_i}/{len(indexed_subjects)})"
      )
      batch_res = await asyncio.to_thread(
          _generate_coloring_svgs_batch_sync,
          req.theme,
          batch,
          assets_dir,
      )
      resolved_svgs.update(batch_res)
      await asyncio.sleep(1.5)

    coloring_pages = [
        {"name": subj.upper(), "svg": resolved_svgs[idx]}
        for idx, subj in indexed_subjects
    ]

    # Build A-Z Tracing Pages (26)
    icon_keys = ["ornament", "star", "tree", "gift", "snowman", "bell"]
    icon_colors = [req.primary_color, req.accent_color, req.secondary_color, "#3B82F6", "#EC4899", "#F97316"]
    all_uppercase = list(string.ascii_uppercase)
    raw_alpha_map = {
        x["letter"].upper(): x["word"] for x in plan.get("alphabets", [])
    }
    alphabets = []
    for i, ltr in enumerate(all_uppercase):
      distractors = random.sample([l for l in all_uppercase if l != ltr], 5)
      hunt_row = distractors + [ltr, ltr]
      random.shuffle(hunt_row)
      alphabets.append({
          "letter": ltr,
          "word": raw_alpha_map.get(ltr, f"{req.theme} {ltr}"),
          "hunt": hunt_row,
          "badge_svg": _mini_icon_svg(icon_keys[i % 6], icon_colors[i % 6], 66),
      })

    # Build Counting Pages 1-15 (15)
    counting_pages = []
    for n in range(1, 16):
      ik = icon_keys[(n - 1) % 6]
      ic = icon_colors[(n - 1) % 6]
      sz = 46 if n <= 10 else 38
      counting_pages.append({
          "num": n,
          "icon_svg": _mini_icon_svg(ik, ic, sz),
      })

    # Build Visual Matching Pages (10)
    matching_pages = []
    for m_idx in range(10):
      chosen = random.sample(list(zip(icon_keys, icon_colors)), 4)
      left_svgs = [_mini_icon_svg(k, c, 48) for k, c in chosen]
      right_svgs = list(left_svgs)
      while right_svgs == left_svgs:
        random.shuffle(right_svgs)
      matching_pages.append({
          "num": m_idx + 1,
          "rows": [
              {"left_svg": l, "right_svg": r}
              for l, r in zip(left_svgs, right_svgs)
          ],
      })

    # Build Pattern Completion Pages (10)
    pattern_pages = []
    for p_idx in range(10):
      pair = random.sample(list(zip(icon_keys, icon_colors)), 3)
      a_ic = _mini_icon_svg(pair[0][0], pair[0][1], 52)
      b_ic = _mini_icon_svg(pair[1][0], pair[1][1], 52)
      c_ic = _mini_icon_svg(pair[2][0], pair[2][1], 52)
      sequences = [
          [a_ic, b_ic, a_ic, b_ic, a_ic],          # ABAB -> B
          [a_ic, a_ic, b_ic, a_ic, a_ic],          # AABA -> B
          [a_ic, b_ic, c_ic, a_ic, b_ic],          # ABCAB -> C
          [b_ic, a_ic, b_ic, a_ic, b_ic],          # BABA -> A
      ]
      pattern_pages.append({"num": p_idx + 1, "sequences": sequences})

    # Build Odd-One-Out Logic Pages (10)
    odd_one_out = []
    for o_idx in range(10):
      rows = []
      for r in range(2):
        main_pair = icon_keys[(o_idx + r) % 6], icon_colors[(o_idx + r) % 6]
        odd_pair = icon_keys[(o_idx + r + 2) % 6], icon_colors[(o_idx + r + 3) % 6]
        row_items = [
            _mini_icon_svg(main_pair[0], main_pair[1], 72),
            _mini_icon_svg(main_pair[0], main_pair[1], 72),
            _mini_icon_svg(main_pair[0], main_pair[1], 72),
            _mini_icon_svg(odd_pair[0], odd_pair[1], 72),
        ]
        random.shuffle(row_items)
        rows.append(row_items)
      odd_one_out.append({"num": o_idx + 1, "rows": rows})

    JOBS[job_id]["status"] = "rendering_100_page_pdf_and_mockups"
    html_rendered = Template(HTML_TEMPLATE).render(
        theme=req.theme,
        age_group=req.age_group,
        p_color=req.primary_color,
        s_color=req.secondary_color,
        a_color=req.accent_color,
        cover_svg=_builtin_cover_svg(req.primary_color, req.secondary_color, req.accent_color),
        welcome_icon=_mini_icon_svg("gift", req.primary_color, 95),
        alphabets=alphabets,
        counting_pages=counting_pages,
        matching_pages=matching_pages,
        pattern_pages=pattern_pages,
        odd_one_out=odd_one_out,
        coloring_pages=coloring_pages,
    )
    html_path = job_dir / "workbook.html"
    html_path.write_text(html_rendered, encoding="utf-8")

    full_pdf_name = f"{req.theme}_Preschool_Activity_Pack_100_Pages.pdf"
    full_pdf_path = job_dir / full_pdf_name

    await asyncio.to_thread(
        _render_pdf_and_store_assets_sync,
        html_path.as_uri(),
        full_pdf_path,
        job_dir,
        req,
    )

    JOBS[job_id]["status"] = "completed"
    JOBS[job_id]["output_dir"] = str(job_dir)
    JOBS[job_id]["files"] = [
        full_pdf_name,
        "Free_10_Page_Sample.pdf",
        "listing_1_main_cover.png",
        "listing_2_inside_preview.png",
    ]
  except Exception as e:
    traceback.print_exc()
    JOBS[job_id]["status"] = f"failed: {str(e)}"


# --- FASTAPI ENDPOINTS ---
@app.post("/generate-book")
async def create_book(req: BookRequest, background_tasks: BackgroundTasks):
  job_id = uuid.uuid4().hex[:8]
  JOBS[job_id] = {"job_id": job_id, "theme": req.theme, "status": "queued"}
  background_tasks.add_task(run_book_pipeline, job_id, req)
  return {
      "message": (
          f"100-page '{req.theme}' commercial workbook generation started."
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