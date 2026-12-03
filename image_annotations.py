"""Draw model predictions and user-marked areas on a photo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def apply_photo_feedback(image_path: Path, result: dict) -> dict:
    """Attach a user-provided correction when the exact photo hash matches."""
    feedback_path = Path(__file__).resolve().parent / "photo_feedback.json"
    if not feedback_path.exists():
        return result
    photo_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    feedback = json.loads(feedback_path.read_text(encoding="utf-8"))
    correction = feedback.get(photo_hash)
    if correction:
        result = dict(result)
        result["manual_feedback"] = correction
    return result


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def annotate_photo(image_path: Path, result: dict, output_dir: Path | None = None) -> tuple[Path, int]:
    """Save a copy of the photo with per-fruit boxes, text, and manual marks."""
    image_path = image_path.resolve()
    output_dir = output_dir or Path(__file__).resolve().parent / "sonuclar"
    output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as opened:
        original = ImageOps.exif_transpose(opened).convert("RGBA")

    width, height = original.size
    scale = max(1, min(width, height) // 150)
    font_size = max(12, min(22, width // 25))
    label_font = _font(max(11, font_size - 2))

    instances = result.get("fruit_instances", [])
    rotten_count = sum(item["freshness_label"] == "Rotten" for item in instances)
    color_by_freshness = {"Fresh": (25, 155, 75, 255), "Semi_Fresh": (230, 145, 0, 255), "Rotten": (220, 30, 45, 255)}
    freshness_text = {"Fresh": "Taze", "Semi_Fresh": "Öncelikli tüket", "Rotten": "Bozulma belirtisi"}

    manual_feedback = result.get("manual_feedback", {})
    marked_areas = manual_feedback.get("marked_areas", [])

    if manual_feedback:
        line2 = f"Kullanıcı düzeltmesi: en çok {manual_feedback.get('remaining_days_max', 1)} gün"
    elif result.get("remaining_days_estimate") is not None:
        line2 = f"Model kalan ömür tahmini: ~{result['remaining_days_estimate']:g} gün"
    elif result.get("shelf_life_supported"):
        line2 = "Kalan süre: güven düşük; tahmin verilmedi"
    else:
        line2 = "Kalan süre: bu ürün için gün etiketi yok"

    if instances:
        line1 = f"Elma: {len(instances)}; kırmızı=Rotten, sarı=belirsiz"
    else:
        line1 = f"{result['product']} | {result['freshness']}"
    line3 = "Kutular meyveyi sınıflandırır; lezyon sınırı değildir"

    banner_h = max(68, font_size * 5 + 8)
    output = Image.new("RGBA", (width, height + banner_h), (18, 23, 32, 255))
    output.alpha_composite(original, (0, banner_h))
    draw = ImageDraw.Draw(output, "RGBA")

    for item in instances:
        x0, y0, x1, y1 = [int(round(value)) for value in item["box"]]
        y0, y1 = y0 + banner_h, y1 + banner_h
        label = item["freshness_label"]
        uncertain = item.get("freshness_uncertain", False)
        color = (230, 145, 0, 255) if uncertain else color_by_freshness.get(label, (230, 145, 0, 255))
        shown_freshness = "Belirsiz" if uncertain else freshness_text.get(label, label)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=scale * 2, outline=color, width=scale * 2)
        text = f"Elma {item['index']}: {shown_freshness} %{item['freshness_confidence'] * 100:.0f}"
        text_box = draw.textbbox((0, 0), text, font=label_font)
        text_w, text_h = text_box[2] - text_box[0], text_box[3] - text_box[1]
        tx = max(0, min(x0, width - text_w - 10))
        ty = max(banner_h, y0 - text_h - 10)
        draw.rounded_rectangle((tx, ty, tx + text_w + 10, ty + text_h + 6), radius=4, fill=color)
        draw.text((tx + 5, ty + 2), text, font=label_font, fill=(255, 255, 255, 255))

    for area in marked_areas:
        points = [(round(x * width), round(y * height) + banner_h) for x, y in area["points"]]
        draw.polygon(points, fill=(235, 25, 35, 52), outline=(255, 30, 40, 255), width=scale * 2)
        label = area.get("label", "İşaretli alan")
        x, y = points[0]
        box = draw.textbbox((0, 0), label, font=label_font)
        tag_w, tag_h = box[2] - box[0], box[3] - box[1]
        tx, ty = max(0, min(x, width - tag_w - 10)), max(banner_h, y - tag_h - 10)
        draw.rounded_rectangle((tx, ty, tx + tag_w + 10, ty + tag_h + 6), radius=4, fill=(190, 15, 28, 235))
        draw.text((tx + 5, ty + 2), label, font=label_font, fill=(255, 255, 255, 255))

    draw.rectangle((0, 0, width, banner_h), fill=(18, 23, 32, 225))
    text_font = _font(font_size)
    y = 5
    for line in (line1, line2, line3):
        while draw.textbbox((0, 0), line, font=text_font)[2] > width - 12 and font_size > 10:
            font_size -= 1
            text_font = _font(font_size)
        draw.text((6, y), line, font=text_font, fill=(255, 255, 255, 255))
        y += font_size + 4

    output_path = output_dir / f"{image_path.stem}_sonuc.jpg"
    suffix = 2
    while output_path.exists():
        output_path = output_dir / f"{image_path.stem}_sonuc_{suffix}.jpg"
        suffix += 1
    output.convert("RGB").save(output_path, quality=94)
    return output_path, rotten_count
