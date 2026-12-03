"""Shared single-image inference helpers for CLI and desktop demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.transforms.functional import to_tensor

from image_annotations import annotate_photo, apply_photo_feedback
from train_mobile import MobileMultiTaskModel

_APPLE_DETECTORS: dict[str, torch.nn.Module] = {}


def _apple_detector(device: torch.device) -> tuple[torch.nn.Module, int]:
    key = str(device)
    detector = _APPLE_DETECTORS.get(key)
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    if detector is None:
        cache_dir = Path(__file__).resolve().parent / "torch_cache" / "hub"
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(cache_dir))
        detector = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=weights,
            box_score_thresh=0.35,
        ).to(device).eval()
        _APPLE_DETECTORS[key] = detector
    apple_id = weights.meta["categories"].index("apple")
    return detector, apple_id


def _predict_apple_crops(image: Image.Image, predictor: dict) -> list[dict]:
    """Detect separate apples, then classify each crop with the trained model."""
    detector, apple_id = _apple_detector(predictor["device"])
    detection_tensor = to_tensor(image).to(predictor["device"])
    with torch.inference_mode():
        detections = detector([detection_tensor])[0]

    width, height = image.size
    candidates = []
    for box, label, score in zip(detections["boxes"], detections["labels"], detections["scores"]):
        confidence = float(score.detach().cpu())
        if int(label) != apple_id or confidence < 0.45:
            continue
        x0, y0, x1, y1 = [float(value) for value in box.detach().cpu().tolist()]
        pad_x, pad_y = (x1 - x0) * 0.025, (y1 - y0) * 0.025
        x0, y0 = max(0.0, x0 - pad_x), max(0.0, y0 - pad_y)
        x1, y1 = min(float(width), x1 + pad_x), min(float(height), y1 + pad_y)
        candidates.append((x0, y0, x1, y1, confidence))
    candidates.sort(key=lambda item: (item[1], item[0]))

    instances = []
    for index, (x0, y0, x1, y1, detection_confidence) in enumerate(candidates, start=1):
        crop = image.crop((round(x0), round(y0), round(x1), round(y1)))
        tensor = predictor["transform"](crop).unsqueeze(0).to(predictor["device"])
        with torch.inference_mode():
            product_logits, freshness_logits, _age = predictor["model"](tensor)
            product_prob = product_logits.softmax(1)[0]
            freshness_prob = freshness_logits.softmax(1)[0]
            product_id = int(product_prob.argmax())
            freshness_id = int(freshness_prob.argmax())
        instances.append({
            "index": index,
            "box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "detector_confidence": round(detection_confidence, 4),
            "product_key": predictor["product_labels"][product_id],
            "product_confidence": round(float(product_prob[product_id]), 4),
            "freshness_label": predictor["freshness_labels"][freshness_id],
            "freshness_confidence": round(float(freshness_prob[freshness_id]), 4),
            "freshness_uncertain": float(freshness_prob[freshness_id]) < 0.60,
        })
    return instances


def load_predictor(model_dir: Path | None = None) -> dict:
    """Load the trained checkpoint once and return all inference components."""
    if model_dir is None:
        model_dir = Path(__file__).resolve().parent / "models" / "mobile_baseline"
    model_dir = model_dir.resolve()
    checkpoint = torch.load(model_dir / "best_model.pth", map_location="cpu", weights_only=False)
    labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
    product_meta = {row["product_label"]: row for row in labels["product_labels"]}
    product_labels = checkpoint["product_labels"]
    freshness_labels = checkpoint["freshness_labels"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # The checkpoint already contains the backbone weights, so inference is offline.
    model = MobileMultiTaskModel(len(product_labels), len(freshness_labels), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return {
        "checkpoint": checkpoint,
        "product_meta": product_meta,
        "product_labels": product_labels,
        "freshness_labels": freshness_labels,
        "device": device,
        "model": model,
        "transform": transform,
    }


def predict_image(image_path: Path, predictor: dict, threshold: float = 0.50) -> dict:
    """Predict produce type, visible freshness, and supported approximate days."""
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        tensor = predictor["transform"](image).unsqueeze(0).to(predictor["device"])
    with torch.inference_mode():
        product_logits, freshness_logits, age_days = predictor["model"](tensor)
        product_prob = product_logits.softmax(1)[0]
        freshness_prob = freshness_logits.softmax(1)[0]
        product_id = int(product_prob.argmax())
        freshness_id = int(freshness_prob.argmax())
        product_confidence = float(product_prob[product_id])
        freshness_confidence = float(freshness_prob[freshness_id])
        elapsed = float(age_days[0])

    product_slug = predictor["product_labels"][product_id]
    freshness = predictor["freshness_labels"][freshness_id]
    product_entry = predictor["product_meta"][product_slug]
    horizons = predictor["checkpoint"].get("rotten_horizons", {})
    horizon = horizons.get(product_slug)
    remaining = max(0.0, float(horizon) - elapsed) if horizon is not None else None
    if product_confidence < threshold or freshness_confidence < threshold:
        remaining = None
    if freshness == "Rotten" and remaining is not None:
        remaining = 0.0

    product_name = product_entry.get("name_tr", product_entry.get("name_en", product_slug))
    if product_confidence < threshold:
        product_name = "Emin değil"
    freshness_text = {
        "Fresh": "Taze görünüyor",
        "Semi_Fresh": "Tazeliği azalmış; öncelikli tüketin",
        "Rotten": "Görünür bozulma belirtisi algılandı",
    }.get(freshness, freshness)
    if freshness_confidence < threshold:
        freshness_text = "Tazelik tahmini belirsiz"

    result = {
        "product": product_name,
        "product_key": product_slug,
        "product_confidence": round(product_confidence, 4),
        "freshness": freshness_text,
        "freshness_label": freshness,
        "freshness_confidence": round(freshness_confidence, 4),
        "elapsed_days_estimate": round(elapsed, 1) if horizon is not None else None,
        "remaining_days_estimate": round(remaining, 1) if remaining is not None else None,
        "shelf_life_supported": horizon is not None,
    }
    if product_slug == "apple":
        result["fruit_instances"] = _predict_apple_crops(image, predictor)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image file to classify")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "models" / "mobile_baseline")
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()
    predictor = load_predictor(args.model_dir)
    result = predict_image(args.image, predictor, args.threshold)
    result = apply_photo_feedback(args.image.resolve(), result)
    annotated_path, rotten_count = annotate_photo(args.image, result)
    result["annotated_image"] = str(annotated_path)
    result["rotten_fruit_count"] = rotten_count
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
