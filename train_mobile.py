"""GPU fine-tuning for produce type, freshness, and elapsed-storage age."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


FRESHNESS = ("Fresh", "Semi_Fresh", "Rotten")
MAX_AGE_DAYS = 35.0


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class ProduceDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict[str, str]], product_to_id: dict[str, int], freshness_to_id: dict[str, int], train: bool):
        self.root = root
        self.rows = rows
        self.product_to_id = product_to_id
        self.freshness_to_id = freshness_to_id
        self.transform = transforms.Compose(
            ([transforms.RandomResizedCrop(224, scale=(0.78, 1.0)),
              transforms.RandomHorizontalFlip(p=0.5),
              transforms.RandomRotation(8),
              transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08)] if train else
             [transforms.Resize(256), transforms.CenterCrop(224)])
            + [transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = self.root / row["prepared_file"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        low = float(row["days_low"]) if row["days_low"] else -1.0
        high = float(row["days_high"]) if row["days_high"] else -1.0
        mid = (low + high) / 2.0 if low >= 0 and high >= 0 else -1.0
        horizon = float(row["rotten_start_day"]) if row["rotten_start_day"] else -1.0
        remaining_low = float(row["remaining_days_low"]) if row["remaining_days_low"] else -1.0
        remaining_high = float(row["remaining_days_high"]) if row["remaining_days_high"] else -1.0
        return (tensor, self.product_to_id[row["product_label"]], self.freshness_to_id[row["class"]],
                low, high, mid, horizon, remaining_low, remaining_high, int(row["age_supervised"]))


class MobileMultiTaskModel(nn.Module):
    def __init__(self, product_count: int, freshness_count: int, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.shared = nn.Sequential(*list(backbone.classifier.children())[:3])
        feature_size = backbone.classifier[0].out_features
        self.product_head = nn.Linear(feature_size, product_count)
        self.freshness_head = nn.Linear(feature_size, freshness_count)
        self.age_head = nn.Linear(feature_size, 1)

    def forward(self, images: torch.Tensor):
        x = self.features(images)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.shared(x)
        product = self.product_head(x)
        freshness = self.freshness_head(x)
        age_days = torch.sigmoid(self.age_head(x).squeeze(1)) * MAX_AGE_DAYS
        return product, freshness, age_days


def normalized_class_weights(rows: list[dict[str, str]], key: str, labels: list[str]) -> torch.Tensor:
    counts = Counter(row[key] for row in rows)
    raw = torch.tensor([(sum(counts.values()) / max(1, len(labels) * counts[label])) ** 0.5 for label in labels], dtype=torch.float32)
    raw = raw / raw.mean()
    return raw


def update_confusion(confusion: torch.Tensor, targets: torch.Tensor, predictions: torch.Tensor) -> None:
    n = confusion.shape[0]
    bins = torch.bincount(targets * n + predictions, minlength=n * n)
    confusion += bins.reshape(n, n).cpu()


def confusion_metrics(confusion: torch.Tensor, labels: list[str]) -> tuple[float, list[dict]]:
    c = confusion.numpy().astype(np.float64)
    support = c.sum(axis=1)
    tp = np.diag(c)
    precision = tp / np.maximum(c.sum(axis=0), 1.0)
    recall = tp / np.maximum(support, 1.0)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    present = support > 0
    rows = [{"label": label, "support": int(support[i]), "precision": float(precision[i]),
             "recall": float(recall[i]), "f1": float(f1[i])} for i, label in enumerate(labels)]
    return float(f1[present].mean()) if present.any() else 0.0, rows


@torch.no_grad()
def evaluate(model, loader, device, product_labels, freshness_labels, horizons):
    model.eval()
    product_cm = torch.zeros((len(product_labels), len(product_labels)), dtype=torch.int64)
    freshness_cm = torch.zeros((len(freshness_labels), len(freshness_labels)), dtype=torch.int64)
    age_interval_errors = []
    age_mid_errors = []
    remaining_interval_errors = []

    for batch in loader:
        images, product, freshness, low, high, mid, horizon, remaining_low, remaining_high, age_mask = batch
        images = images.to(device, non_blocking=True)
        product = product.to(device, non_blocking=True)
        freshness = freshness.to(device, non_blocking=True)
        low = low.to(device, non_blocking=True)
        high = high.to(device, non_blocking=True)
        mid = mid.to(device, non_blocking=True)
        horizon = horizon.to(device, non_blocking=True)
        remaining_low = remaining_low.to(device, non_blocking=True)
        remaining_high = remaining_high.to(device, non_blocking=True)
        age_mask = age_mask.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            product_logits, freshness_logits, age_days = model(images)
        pred_product = product_logits.argmax(1)
        pred_freshness = freshness_logits.argmax(1)
        update_confusion(product_cm, product.cpu(), pred_product.cpu())
        update_confusion(freshness_cm, freshness.cpu(), pred_freshness.cpu())

        mask = age_mask.bool()
        if mask.any():
            pred = age_days[mask].float().cpu()
            lo, hi, midpoint = low[mask].float().cpu(), high[mask].float().cpu(), mid[mask].float().cpu()
            distance = torch.maximum(torch.maximum(lo - pred, pred - hi), torch.zeros_like(pred))
            age_interval_errors.extend(distance.tolist())
            age_mid_errors.extend((pred - midpoint).abs().tolist())
            horizon_mask = mask & (horizon >= 0)
            if horizon_mask.any():
                predicted_remaining = torch.clamp(horizon[horizon_mask] - age_days[horizon_mask], min=0).float().cpu()
                target_low = remaining_low[horizon_mask].float().cpu()
                target_high = remaining_high[horizon_mask].float().cpu()
                valid_remaining = (target_low >= 0) & (target_high >= 0)
                if valid_remaining.any():
                    distance = torch.maximum(torch.maximum(target_low[valid_remaining] - predicted_remaining[valid_remaining],
                                                           predicted_remaining[valid_remaining] - target_high[valid_remaining]),
                                             torch.zeros_like(predicted_remaining[valid_remaining]))
                    remaining_interval_errors.extend(distance.tolist())

    product_f1, product_rows = confusion_metrics(product_cm, product_labels)
    freshness_f1, freshness_rows = confusion_metrics(freshness_cm, freshness_labels)
    age_metrics = {
        "interval_distance_days": float(np.mean(age_interval_errors)) if age_interval_errors else None,
        "midpoint_mae_days": float(np.mean(age_mid_errors)) if age_mid_errors else None,
        "remaining_interval_distance_days": float(np.mean(remaining_interval_errors)) if remaining_interval_errors else None,
    }
    return {"product_macro_f1": product_f1, "freshness_macro_f1": freshness_f1,
            "product_metrics": product_rows, "freshness_metrics": freshness_rows,
            "product_confusion": product_cm.tolist(), "freshness_confusion": freshness_cm.tolist(),
            "age_metrics": age_metrics}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "training_data_mobile")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "models" / "mobile_baseline")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=0, help="Debug için ilk N train örneği; 0 tüm veri.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı; GPU eğitimi başlatılmadı.")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)

    data_root = args.data.resolve()
    labels = json.loads((data_root / "labels.json").read_text(encoding="utf-8"))
    product_meta = labels["product_labels"]
    product_labels = [item["product_label"] for item in product_meta]
    product_to_id = {label: index for index, label in enumerate(product_labels)}
    freshness_labels = list(labels["freshness_labels"])
    freshness_to_id = {label: index for index, label in enumerate(freshness_labels)}
    horizons = {row["product_label"]: int(row["rotten_start_day"])
                for row in read_rows(data_root / "rotten_horizons.csv")}

    manifest = read_rows(data_root / "manifest.csv")
    split_rows = {split: [row for row in manifest if row["split"] == split] for split in ("train", "validation", "test")}
    if args.limit_train:
        split_rows["train"] = split_rows["train"][:args.limit_train]
    for split in ("train", "validation", "test"):
        missing = sorted(set(product_labels) - {row["product_label"] for row in split_rows[split]})
        if missing:
            raise ValueError(f"{split} bölümünde ürün etiketi eksik: {missing}")

    train_ds = ProduceDataset(data_root, split_rows["train"], product_to_id, freshness_to_id, True)
    val_ds = ProduceDataset(data_root, split_rows["validation"], product_to_id, freshness_to_id, False)
    test_ds = ProduceDataset(data_root, split_rows["test"], product_to_id, freshness_to_id, False)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers,
                   "pin_memory": True, "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    model = MobileMultiTaskModel(len(product_labels), len(freshness_labels)).to(device)
    product_weights = normalized_class_weights(split_rows["train"], "product_label", product_labels).to(device)
    freshness_weights = normalized_class_weights(split_rows["train"], "class", list(freshness_labels)).to(device)
    product_loss_fn = nn.CrossEntropyLoss(weight=product_weights)
    freshness_loss_fn = nn.CrossEntropyLoss(weight=freshness_weights)
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 1.0e-4},
        {"params": list(model.shared.parameters()) + list(model.product_head.parameters()) +
                    list(model.freshness_head.parameters()) + list(model.age_head.parameters()), "lr": 5.0e-4},
    ], weight_decay=1.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "labels.json", {**labels, "rotten_horizons": horizons,
                                       "image_size": 224, "normalization": "ImageNet mean/std"})
    log_rows = []
    best_score = -1.0
    started = time.time()
    print(f"GPU: {torch.cuda.get_device_name(0)}; VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB", flush=True)
    print(f"Train={len(train_ds):,}; validation={len(val_ds):,}; test={len(test_ds):,}; products={len(product_labels)}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        product_sum = 0.0
        freshness_sum = 0.0
        age_sum = 0.0
        age_batches = 0
        epoch_started = time.time()
        for step, batch in enumerate(train_loader, 1):
            images, product, freshness, low, high, mid, horizon, remaining_low, remaining_high, age_mask = batch
            images = images.to(device, non_blocking=True)
            product = product.to(device, non_blocking=True)
            freshness = freshness.to(device, non_blocking=True)
            low = low.to(device, non_blocking=True)
            high = high.to(device, non_blocking=True)
            mid = mid.to(device, non_blocking=True)
            horizon = horizon.to(device, non_blocking=True)
            age_mask = age_mask.to(device, non_blocking=True).bool()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                p_logits, f_logits, age_days = model(images)
                p_loss = product_loss_fn(p_logits, product)
                f_loss = freshness_loss_fn(f_logits, freshness)
                if age_mask.any():
                    age_loss = F.smooth_l1_loss(age_days[age_mask] / MAX_AGE_DAYS, mid[age_mask] / MAX_AGE_DAYS)
                else:
                    age_loss = torch.zeros((), device=device)
                loss = p_loss + f_loss + 1.5 * age_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
            product_sum += float(p_loss.detach())
            freshness_sum += float(f_loss.detach())
            if age_mask.any():
                age_sum += float(age_loss.detach())
                age_batches += 1
            if step % 100 == 0:
                print(f"Epoch {epoch}/{args.epochs} batch {step}/{len(train_loader)} "
                      f"loss={loss_sum / step:.4f} GPU={torch.cuda.memory_allocated() / 1024**3:.2f}GB", flush=True)

        scheduler.step()
        validation = evaluate(model, val_loader, device, product_labels, list(freshness_labels), horizons)
        score = (validation["product_macro_f1"] + validation["freshness_macro_f1"]) / 2.0
        row = {
            "epoch": epoch, "train_loss": loss_sum / max(1, len(train_loader)),
            "train_product_loss": product_sum / max(1, len(train_loader)),
            "train_freshness_loss": freshness_sum / max(1, len(train_loader)),
            "train_age_loss": age_sum / max(1, age_batches),
            "validation_product_macro_f1": validation["product_macro_f1"],
            "validation_freshness_macro_f1": validation["freshness_macro_f1"],
            "validation_age_interval_distance_days": validation["age_metrics"]["interval_distance_days"],
            "epoch_seconds": round(time.time() - epoch_started, 1),
        }
        log_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with (output / "training_log.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0]))
            writer.writeheader()
            writer.writerows(log_rows)

        checkpoint = {"state_dict": model.state_dict(), "product_labels": product_labels,
                      "freshness_labels": list(freshness_labels), "rotten_horizons": horizons,
                      "epoch": epoch, "validation": validation, "image_size": 224}
        torch.save(checkpoint, output / "last_checkpoint.pth")
        if score > best_score:
            best_score = score
            torch.save(checkpoint, output / "best_model.pth")
            write_json(output / "best_validation_metrics.json", validation)

    best = torch.load(output / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    test_metrics = evaluate(model, test_loader, device, product_labels, list(freshness_labels), horizons)
    write_json(output / "test_metrics.json", test_metrics)
    print("TEST", json.dumps({"product_macro_f1": test_metrics["product_macro_f1"],
                              "freshness_macro_f1": test_metrics["freshness_macro_f1"],
                              "age_metrics": test_metrics["age_metrics"]}, ensure_ascii=False), flush=True)
    print(f"Eğitim tamamlandı. Süre={time.time() - started:.1f}s; en iyi epoch={best['epoch']}; çıktı={output}", flush=True)
    return 0


if __name__ == "__main__":
    main()
