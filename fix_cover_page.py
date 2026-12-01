import json
from pathlib import Path
import tempfile

from jinja2 import Template
from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = BASE_DIR / "outputs"
CACHE_DIR = OUTPUT_ROOT / "animal_png_cache_hq" / "christmas_with_jungle_animals"

COVER_ONLY_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Bubblegum+Sans&family=Fredoka:wght@600;700&display=swap" rel="stylesheet">
<style>
  @page { size: A4; margin: 0; }
  html, body {
    margin: 0; padding: 0; width: 210mm; height: 297mm;
    font-family: 'Fredoka', sans-serif; background: #FFF; overflow: hidden;
  }
  .candy-border {
    width: 210mm; height: 297mm; padding: 7mm; box-sizing: border-box;
    background: repeating-linear-gradient(
      45deg, {{ p.primary }}, {{ p.primary }} 14px, #FFF 14px, #FFF 28px,
      {{ p.secondary }} 28px, {{ p.secondary }} 42px, #FFF 42px, #FFF 56px
    );
  }
</style>
</head>
<body>
  <div class="candy-border">
    <div style="width:100%; height:100%; border-radius:26px; background:radial-gradient(circle at top, #FFFBEB 0%, #FFFDF9 65%, {{ p.soft_bg }} 100%); border:5px solid {{ p.accent }}; padding:8mm; box-sizing:border-box; display:flex; flex-direction:column; justify-content:space-between; text-align:center;">

      <!-- Unobstructed Full-Width Title Card -->
      <div style="background:#FFFFFF; border-radius:26px; padding:12px 16px; border:4px solid {{ p.secondary }}; box-shadow:0 10px 22px rgba(0,0,0,0.14);">
        <div style="font-size:10.5pt; font-weight:700; color:{{ p.primary }}; letter-spacing:1.4px;">
          ★ CHRISTMAS WITH JUNGLE ANIMALS • AGES 3-5 ★
        </div>
        <h1 style="font-family:'Bubblegum Sans', cursive; font-size:34pt; color:{{ p.secondary }}; margin:2mm 0 0 0; line-height:1.03; text-shadow:2px 3px 0px #FDE68A;">
          CHRISTMAS JUNGLE ACTIVITY PACK
        </h1>
      </div>

      <!-- Jungle Illustration with Badge on Top-Left Corner of Image -->
      <div style="position:relative; width:176mm; height:132mm; margin:1mm auto;">
        <div style="position:absolute; top:-12px; left:-10px; width:30mm; height:30mm; background:#FFFDF9; color:#EA580C; border-radius:50%; border:4.5px solid #EA580C; box-shadow:0 8px 18px rgba(0,0,0,0.28); display:flex; flex-direction:column; justify-content:center; align-items:center; transform:rotate(-12deg); z-index:20;">
          <span style="font-size:19pt; font-weight:700; line-height:0.95;">100+</span>
          <span style="font-size:9pt; font-weight:700; line-height:1.05;">PDF<br>pages</span>
        </div>

        <div style="width:100%; height:100%; border-radius:22px; overflow:hidden; border:6px solid #FFFFFF; outline:4px solid {{ p.accent }}; box-shadow:0 14px 28px rgba(0,0,0,0.22); position:relative;">
          <img src="{{ cover_uri }}" style="width:100%; height:100%; object-fit:cover;">
          <div style="position:absolute; bottom:10px; left:50%; transform:translateX(-50%); background:rgba(15,23,42,0.86); color:#FACC15; padding:5px 20px; border-radius:20px; font-size:11pt; font-weight:700; white-space:nowrap;">
            {{ tagline }}
          </div>
        </div>
      </div>

      <!-- 3 Feature Badges -->
      <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:9px;">
        {% for badge in feature_badges %}
        <div style="background:#FFFFFF; border:2.5px solid {{ p.secondary }}; border-bottom:5px solid {{ p.secondary }}; border-radius:14px; padding:8px 6px; font-size:10.5pt; font-weight:700; color:#1E293B;">
          {{ badge }}
        </div>
        {% endfor %}
      </div>

      <!-- Bottom Instant Download Strip -->
      <div style="background:linear-gradient(90deg, {{ p.primary }}, {{ p.secondary }}); color:#fff; padding:10px; border-radius:16px; font-size:12.5pt; font-weight:700;">
        INSTANT PRINTABLE A4 PDF • PRINT UNLIMITED COPIES AT HOME
      </div>
    </div>
  </div>
</body>
</html>
"""


def replace_page_one_only(target_pdf: Path, new_cover_pdf: Path):
  if not target_pdf.exists():
    return
  cover_reader = PdfReader(str(new_cover_pdf))
  original_reader = PdfReader(str(target_pdf))

  writer = PdfWriter()
  writer.add_page(cover_reader.pages[0])
  for page in original_reader.pages[1:]:
    writer.add_page(page)

  temp_pdf = target_pdf.with_suffix(".tmp.pdf")
  with open(temp_pdf, "wb") as f:
    writer.write(f)
  temp_pdf.replace(target_pdf)
  print(f"Replaced Page 1 in {target_pdf.name} (total pages: {len(writer.pages)})")


def main():
  matches = sorted(
      OUTPUT_ROOT.glob("**/Christmas_Jungle_Activity_Pack_100_Pages.pdf"),
      key=lambda p: p.stat().st_mtime,
      reverse=True,
  )
  if not matches:
    raise FileNotFoundError("Christmas_Jungle_Activity_Pack_100_Pages.pdf not found in outputs.")

  main_pdf = matches[0]
  job_dir = main_pdf.parent

  palette = {
      "primary": "#B91C1C",
      "secondary": "#166534",
      "accent": "#F59E0B",
      "soft_bg": "#FFFDF9",
  }
  tagline = "100 pages of festive fun with adorable jungle animals!"
  feature_badges = ["🦁 26 Jungle A–Z Pages", "🎁 Counting & Matching", "🎨 18 Coloring Pages"]

  bp_file = CACHE_DIR / "blueprint.json"
  if bp_file.exists():
    bp = json.loads(bp_file.read_text(encoding="utf-8"))
    palette = bp.get("palette", palette)
    tagline = bp.get("tagline", tagline)
    feature_badges = bp.get("feature_badges", feature_badges)

  with tempfile.TemporaryDirectory() as tmp_str:
    tmp_dir = Path(tmp_str)
    cover_png = CACHE_DIR / "cover.png"

    if not cover_png.exists():
      reader = PdfReader(str(main_pdf))
      largest = max(reader.pages[0].images, key=lambda im: len(im.data))
      cover_png = tmp_dir / "extracted_cover.png"
      cover_png.write_bytes(largest.data)

    html_path = tmp_dir / "cover_fix.html"
    new_cover_pdf = tmp_dir / "new_cover.pdf"

    html_path.write_text(
        Template(COVER_ONLY_HTML).render(
            p=palette,
            tagline=tagline,
            feature_badges=feature_badges,
            cover_uri=cover_png.as_uri(),
        ),
        encoding="utf-8",
    )

    with sync_playwright() as p:
      browser = p.chromium.launch()
      page = browser.new_page(viewport={"width": 794, "height": 1123})
      page.goto(html_path.as_uri(), wait_until="networkidle", timeout=60000)
      page.evaluate("document.fonts.ready")
      page.pdf(path=str(new_cover_pdf), format="A4", print_background=True)
      browser.close()

    replace_page_one_only(main_pdf, new_cover_pdf)
    replace_page_one_only(job_dir / "Free_10_Page_Sample.pdf", new_cover_pdf)


if __name__ == "__main__":
  main()