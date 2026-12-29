import asyncio
import io
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path

import arabic_reshaper
import fitz  # PyMuPDF
from bidi.algorithm import get_display
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
CUSTOM_FONT_PATH = os.getenv("ARABIC_FONT_PATH", "").strip()

CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]

# In-memory user preferences (size, color, position)
USER_PREFS: dict[int, dict] = {}
DEFAULT_PREFS = {
    "font_size": 16,
    "text_color": "#dc2626",
    "bg_color": "#ffffff",
    "position": "above",  # above | below
    "footer_sheet": True,
}

# Candidate Arabic fonts across Linux / Windows / macOS / Termux
FONT_SEARCH_PATHS = [
    CUSTOM_FONT_PATH,
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]


def get_prefs(user_id: int) -> dict:
    if user_id not in USER_PREFS:
        USER_PREFS[user_id] = DEFAULT_PREFS.copy()
    return USER_PREFS[user_id]


def load_arabic_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_SEARCH_PATHS:
        if path and os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def ar_shape(text: str) -> str:
    """Reshape & reorder Arabic text for accurate RTL rendering in Pillow."""
    if not text:
        return ""
    try:
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except Exception:
        return text


def hex_to_rgb(hex_color: str, fallback=(220, 38, 38)) -> tuple[int, int, int]:
    c = (hex_color or "").strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return fallback
    try:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
    except ValueError:
        return fallback


def rects_hit(a, b, pad=2) -> bool:
    return not (a[2] + pad <= b[0] or a[0] - pad >= b[2] or a[3] + pad <= b[1] or a[1] - pad >= b[3])


def wrap_text_px(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), ar_shape(cand), font=font)
        if (bbox[2] - bbox[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def call_gemini_page(client: genai.Client, jpeg_bytes: bytes, page_num: int) -> list[dict]:
    prompt = f"""You are a professional medical & nursing translator (English to Arabic).
Look at this PDF slide image (page {page_num}). Extract EVERY meaningful English heading, bullet, sentence, table cell, and anatomical/diagram label visible in the image (skip pure numbers, years like 2026-2027, angles like 5-15°, page numbers, and watermarks).
Translate each item accurately and concisely into clear medical Arabic.

Return ONLY a valid JSON array with no markdown fences, where each item has:
- "en": the exact English text
- "ar": concise, accurate Arabic medical translation
- "box_2d": [ymin, xmin, ymax, xmax] integers from 0 to 1000 giving the exact tight bounding box of that English text."""

    last_err = None
    for model in CANDIDATE_MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                raw = (resp.text or "[]").strip()
                raw = re.sub(r"^```json\s*", "", raw, flags=re.IGNORECASE)
                raw = re.sub(r"```\s*$", "", raw).strip()
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return parsed
                return []
            except Exception as exc:
                msg = str(exc)
                last_err = exc
                if "404" in msg:
                    break  # try next model
                if ("429" in msg or "503" in msg) and attempt == 0:
                    time.sleep(8)
                    continue
                break
    raise RuntimeError(f"Gemini error on page {page_num}: {last_err}")


def render_translated_page(orig_img: Image.Image, items: list[dict], prefs: dict) -> Image.Image:
    W, H = orig_img.size
    font_px = int(prefs.get("font_size", 16))
    text_rgb = hex_to_rgb(prefs.get("text_color", "#dc2626"), (220, 38, 38))
    bg_rgb = hex_to_rgb(prefs.get("bg_color", "#ffffff"), (255, 255, 255))
    prefer_above = prefs.get("position", "above") == "above"
    add_footer = bool(prefs.get("footer_sheet", True))

    parsed_items = []
    for it in items:
        if not isinstance(it, dict):
            continue
        ar = str(it.get("ar", "")).strip()
        en = str(it.get("en", "")).strip()
        box = it.get("box_2d")
        if not ar or not isinstance(box, list) or len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = box
        parsed_items.append({
            "en": en,
            "ar": ar,
            "x0": (xmin / 1000.0) * W,
            "y0": (ymin / 1000.0) * H,
            "x1": (xmax / 1000.0) * W,
            "y1": (ymax / 1000.0) * H,
        })
    parsed_items.sort(key=lambda x: (x["y0"], x["x0"]))

    # Prepare bottom full-size translation sheet (zero slicing of logos/diagrams!)
    temp_draw = ImageDraw.Draw(orig_img.copy())
    footer_font = load_arabic_font(font_px)
    sub_font = load_arabic_font(max(11, int(font_px * 0.78)))
    title_font = load_arabic_font(max(15, int(font_px * 1.1)))

    footer_rows = []
    extra_h = 0
    if add_footer and parsed_items:
        col_w = W - 48
        for idx, it in enumerate(parsed_items, 1):
            wrapped = wrap_text_px(temp_draw, f"{idx}. {it['ar']}", footer_font, col_w)
            footer_rows.append((wrapped, it["en"]))
        line_h = int(font_px * 1.55)
        extra_h = int(font_px * 2.4) + sum(len(r[0]) * line_h + int(font_px * 1.2) for r in footer_rows) + 28

    out_img = Image.new("RGB", (W, H + extra_h), (255, 255, 255))
    out_img.paste(orig_img.convert("RGB"), (0, 0))
    draw = ImageDraw.Draw(out_img)

    # Strict collision-free overlay placement (NEVER hides neighboring English text!)
    eng_boxes = [(it["x0"], it["y0"], it["x1"], it["y1"]) for it in parsed_items]
    placed_pills = []
    base_pill = max(10, min(font_px, 18))

    for idx, it in enumerate(parsed_items, 1):
        placed = None
        for pf in [base_pill, max(9, int(base_pill * 0.85)), max(9, int(base_pill * 0.72))]:
            pfont = load_arabic_font(pf)
            max_wrap = min(W - 16, max(120, int((it["x1"] - it["x0"]) + 60)))
            wrapped = wrap_text_px(draw, it["ar"], pfont, max_wrap)
            if len(wrapped) > 2 and pf > 9:
                continue
            pad_h, pad_v = 6, 3
            line_step = int(pf * 1.32)
            max_tw = 0
            for wl in wrapped:
                bb = draw.textbbox((0, 0), ar_shape(wl), font=pfont)
                max_tw = max(max_tw, bb[2] - bb[0])
            pill_w = min(W - 12, int(max_tw + pad_h * 2))
            pill_h = len(wrapped) * line_step + pad_v * 2
            cx = (it["x0"] + it["x1"]) / 2
            px = max(6, min(W - pill_w - 6, int(cx - pill_w / 2)))

            cand_above = (px, int(it["y0"] - pill_h - 3), px + pill_w, int(it["y0"] - 3))
            cand_below = (px, int(it["y1"] + 3), px + pill_w, int(it["y1"] + 3 + pill_h))
            cand_right = (int(it["x1"] + 5), int((it["y0"] + it["y1"] - pill_h) / 2), int(it["x1"] + 5 + pill_w), int((it["y0"] + it["y1"] + pill_h) / 2))
            cand_left = (int(it["x0"] - pill_w - 5), int((it["y0"] + it["y1"] - pill_h) / 2), int(it["x0"] - 5), int((it["y0"] + it["y1"] + pill_h) / 2))

            order = [cand_above, cand_below, cand_right, cand_left] if prefer_above else [cand_below, cand_above, cand_right, cand_left]
            for cand in order:
                if cand[0] < 3 or cand[2] > W - 3 or cand[1] < 3 or cand[3] > H - 3:
                    continue
                if any(rects_hit(cand, eb, 1) for eb in eng_boxes):
                    continue
                if any(rects_hit(cand, pp, 2) for pp in placed_pills):
                    continue
                placed = (cand, pfont, wrapped, line_step, pad_h, pad_v)
                break
            if placed:
                break

        if placed:
            rect, pfont, wrapped, line_step, pad_h, pad_v = placed
            placed_pills.append(rect)
            draw.rounded_rectangle(rect, radius=4, fill=bg_rgb, outline=text_rgb, width=1)
            for li, wl in enumerate(wrapped):
                shaped = ar_shape(wl)
                bb = draw.textbbox((0, 0), shaped, font=pfont)
                tw = bb[2] - bb[0]
                tx = rect[2] - pad_h - tw
                ty = rect[1] + pad_v + li * line_step
                draw.text((tx, ty), shaped, fill=text_rgb, font=pfont)
        elif add_footer:
            r = 10
            bx = int(max(r + 2, min(W - r - 2, it["x0"] - r - 4)))
            by = int(max(r + 2, min(H - r - 2, (it["y0"] + it["y1"]) / 2)))
            if any(rects_hit((bx - r, by - r, bx + r, by + r), eb, 0) for eb in eng_boxes):
                bx = int(min(W - r - 2, it["x1"] + r + 4))
            placed_pills.append((bx - r, by - r, bx + r, by + r))
            draw.ellipse((bx - r, by - r, bx + r, by + r), fill=text_rgb)
            nfont = load_arabic_font(11)
            label = str(idx)
            bb = draw.textbbox((0, 0), label, font=nfont)
            draw.text((bx - (bb[2] - bb[0]) / 2, by - (bb[3] - bb[1]) / 2 - 1), label, fill=(255, 255, 255), font=nfont)

    # Draw bottom full-size translation section
    if add_footer and footer_rows:
        draw.rectangle((0, H, W, H + extra_h), fill=(248, 250, 252))
        draw.line((0, H + 1, W, H + 1), fill=(203, 213, 225), width=2)
        cur_y = H + 12
        title_s = ar_shape(f"الترجمة الكاملة للصفحة ({len(parsed_items)} عنصر):")
        tbb = draw.textbbox((0, 0), title_s, font=title_font)
        draw.text((W - 22 - (tbb[2] - tbb[0]), cur_y), title_s, fill=(15, 118, 110), font=title_font)
        cur_y += int(font_px * 2.0)
        line_h = int(font_px * 1.55)
        for wrapped, en_txt in footer_rows:
            for wl in wrapped:
                shaped = ar_shape(wl)
                bb = draw.textbbox((0, 0), shaped, font=footer_font)
                draw.text((W - 22 - (bb[2] - bb[0]), cur_y), shaped, fill=text_rgb, font=footer_font)
                cur_y += line_h
            if en_txt:
                draw.text((22, cur_y - 2), en_txt[:115], fill=(71, 85, 105), font=sub_font)
            cur_y += int(font_px * 1.1)

    return out_img


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "أهلاً بك في **بوت ترجمة الملازم الطبية بالذكاء الاصطناعي** 🩺📚\n\n"
        "أرسل لي أي ملف **PDF طبي** (نصي أو مصوّر أو سلايدات ملونة) وسأقوم بترجمة جميع صفحاته إلى العربية الطبية الدقيقة وإرسال الملف النهائي إليك مباشرةً.\n\n"
        "⚙️ **أوامر سريعة:**\n"
        "• `/size 18` — تغيير حجم الخط (من 10 إلى 32)\n"
        "• `/color #dc2626` — تغيير لون الخط (أحمر، أزرق، أخضر...)\n"
        "• `/pos above` أو `/pos below` — وضع الترجمة أعلى أو أسفل النص\n"
        "• `/help` — عرض المساعدة"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    p = get_prefs(update.effective_user.id)
    text = (
        "💡 **إعداداتك الحالية:**\n"
        f"• حجم الخط: `{p['font_size']}`\n"
        f"• لون الخط: `{p['text_color']}`\n"
        f"• الموضع: `{p['position']}`\n\n"
        "أرسل أي ملف PDF مباشرةً وسأبدأ ترجمته لك!"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def size_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("مثال: `/size 18` (بين 10 و 32)", parse_mode="Markdown")
        return
    try:
        val = max(10, min(32, int(context.args[0])))
        get_prefs(update.effective_user.id)["font_size"] = val
        await update.message.reply_text(f"تم ضبط حجم الخط على {val} ✅")
    except ValueError:
        await update.message.reply_text("يرجى إدخال رقم صحيح، مثل: `/size 16`", parse_mode="Markdown")


async def color_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("مثال: `/color #dc2626` أو `/color #1d4ed8`", parse_mode="Markdown")
        return
    c = context.args[0].strip()
    if not re.match(r"^#[0-9a-fA-F]{3,6}$", c):
        await update.message.reply_text("استخدم صيغة لون Hex مثل: `#dc2626`", parse_mode="Markdown")
        return
    get_prefs(update.effective_user.id)["text_color"] = c
    await update.message.reply_text(f"تم تغيير لون الترجمة إلى {c} ✅")


async def pos_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args or context.args[0].lower() not in ("above", "below"):
        await update.message.reply_text("اكتب `/pos above` أو `/pos below`", parse_mode="Markdown")
        return
    val = context.args[0].lower()
    get_prefs(update.effective_user.id)["position"] = val
    ar_pos = "أعلى النص" if val == "above" else "أسفل النص"
    await update.message.reply_text(f"تم ضبط موضع الترجمة: {ar_pos} ✅")


async def handle_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE):
    doc = update.message.document
    if not doc or not (doc.file_name or "").lower().endswith(".pdf"):
        await update.message.reply_text("يرجى إرسال ملف بصيغة PDF فقط 📄")
        return

    prefs = get_prefs(update.effective_user.id)
    status_msg = await update.message.reply_text("⏳ جاري استلام ملف PDF وتجهيزه...")

    client = genai.Client(api_key=GEMINI_API_KEY)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "input.pdf"
        out_path = Path(tmpdir) / f"{Path(doc.file_name).stem}_مترجم.pdf"

        tg_file = await doc.get_file()
        await tg_file.download_to_drive(custom_path=str(in_path))

        pdf = fitz.open(str(in_path))
        total_pages = len(pdf)
        out_images: list[Image.Image] = []

        for idx in range(total_pages):
            page_num = idx + 1
            try:
                await status_msg.edit_text(
                    f"✨ جاري ترجمة الصفحة **{page_num}** من **{total_pages}** بالذكاء الاصطناعي...",
                    parse_mode="Markdown",
                )
            except Exception:
                pass

            page = pdf[idx]
            zoom = min(1.8, 1280.0 / max(1.0, page.rect.width))
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            pil_img = Image.open(io.BytesIO(pix.tobytes("jpeg")))

            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)

            items = await asyncio.to_thread(call_gemini_page, client, buf.getvalue(), page_num)
            translated_img = await asyncio.to_thread(render_translated_page, pil_img, items, prefs)
            out_images.append(translated_img.convert("RGB"))

        pdf.close()

        if not out_images:
            await status_msg.edit_text("لم أتمكن من قراءة أي صفحات من الملف.")
            return

        await status_msg.edit_text("📦 جاري تجميع وإرسال ملف PDF النهائي...")
        out_images[0].save(
            str(out_path),
            "PDF",
            resolution=130.0,
            save_all=True,
            append_images=out_images[1:],
        )

        with open(out_path, "rb") as f:
            await update.message.reply_document(
                document=f,
                filename=out_path.name,
                caption=f"✅ تمت ترجمة **{total_pages}** صفحة بالذكاء الاصطناعي الطبي!\nبالتوفيق في دراستك 🩺",
                parse_mode="Markdown",
            )
        await status_msg.delete()


def main():
    if not TELEGRAM_BOT_TOKEN:
        raise SystemExit("ERROR: ضع TELEGRAM_BOT_TOKEN في ملف .env")
    if not GEMINI_API_KEY:
        raise SystemExit("ERROR: ضع GEMINI_API_KEY في ملف .env")

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("size", size_cmd))
    app.add_handler(CommandHandler("color", color_cmd))
    app.add_handler(CommandHandler("pos", pos_cmd))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_pdf))

    logger.info("Medical PDF Translator Bot is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
