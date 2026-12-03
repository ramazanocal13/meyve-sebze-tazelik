"""Prepare a multi-task mobile vision dataset from training_data_v2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


FRESHNESS = ("Fresh", "Semi_Fresh", "Rotten")
SPLITS = ("train", "validation", "test")
RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}

PRODUCT_INFO = {
    "apple": ("Apple", "Elma"), "banana": ("Banana", "Muz"),
    "bell_pepper": ("Bell Pepper", "Dolmalık biber"),
    "bitter_gourd": ("Bitter Gourd", "Acı kavun"), "carrot": ("Carrot", "Havuç"),
    "cucumber": ("Cucumber", "Salatalık"), "eggplant": ("Eggplant", "Patlıcan"),
    "grape": ("Grape", "Üzüm"), "guava": ("Guava", "Guava"),
    "jujube": ("Jujube", "Hünnap"), "kaki": ("Persimmon", "Trabzon hurması"),
    "lime": ("Lime", "Misket limonu"), "mango": ("Mango", "Mango"),
    "okra": ("Okra", "Bamya"), "orange": ("Orange", "Portakal"),
    "papaya": ("Papaya", "Papaya"), "peach": ("Peach", "Şeftali"),
    "pear": ("Pear", "Armut"), "pineapple": ("Pineapple", "Ananas"),
    "pomegranate": ("Pomegranate", "Nar"), "potato": ("Potato", "Patates"),
    "strawberry": ("Strawberry", "Çilek"), "tomato": ("Tomato", "Domates"),
    "watermelon": ("Watermelon", "Karpuz"),
}


def infer_product(source_folder: str) -> str:
    leaf = source_folder.replace("\\", "/").split("/")[-1].casefold()
    leaf = re.sub(r"\([^)]*\)", " ", leaf)
    leaf = re.sub(r"semi[\s_-]*fresh|fresh|rotten", " ", leaf)
    name = " ".join(re.findall(r"[a-z]+", leaf))
    aliases = {
        "grapes": "grape", "bitter melon": "bitter gourd", "bittermelon": "bitter gourd",
        "bellpepper": "bell pepper", "okara": "okra",
    }
    name = aliases.get(name, name)
    slug = name.replace(" ", "_")
    if slug not in PRODUCT_INFO:
        raise ValueError(f"Ürün adı klasörden güvenle çıkarılamadı: {source_folder} -> {name}")
    return slug


def age_interval(source_folder: str) -> tuple[int | None, int | None]:
    match = re.search(r"\(\s*(\d+)\s*[-–]\s*(\d+)\s*\)", source_folder)
    if not match:
        return None, None
    low, high = int(match.group(1)), int(match.group(2))
    if low > high:
        raise ValueError(f"Gün aralığı ters: {source_folder}")
    return low, high


def family_key(source_file: str) -> str:
    # Put an augmented image and its named source photo in the same split.
    filename = source_file.replace("\\", "/").rsplit("/", 1)[-1]
    stem = Path(filename).stem.casefold()
    stem = re.sub(r"^(?:aug_\d+_)+", "", stem)
    return stem


def split_families(families: dict[str, list[dict]], seed: int) -> dict[str, str]:
    """Split related image families within each source folder, close to 80/10/10."""
    total = sum(len(rows) for rows in families.values())
    targets = [total * RATIOS[split] for split in SPLITS]
    best: dict[str, str] | None = None
    best_score = float("inf")
    for attempt in range(10):
        rng = random.Random(seed + attempt)
        items = list(families.items())
        rng.shuffle(items)
        items.sort(key=lambda item: len(item[1]), reverse=True)
        counts = [0, 0, 0]
        family_counts = [0, 0, 0]
        assignment: dict[str, str] = {}
        for index, (key, rows) in enumerate(items):
            remaining = len(items) - index
            empty = [i for i, n in enumerate(family_counts) if n == 0]
            candidates = empty if remaining <= len(empty) else list(range(3))
            options = []
            for split_index in candidates:
                trial = counts.copy()
                trial[split_index] += len(rows)
                score = sum(((trial[i] - targets[i]) / max(targets[i], 1.0)) ** 2 for i in range(3))
                options.append((score, rng.random(), split_index))
            _, _, chosen = min(options)
            counts[chosen] += len(rows)
            family_counts[chosen] += 1
            assignment[key] = SPLITS[chosen]
        score = sum(((counts[i] - targets[i]) / max(targets[i], 1.0)) ** 2 for i in range(3))
        if score < best_score:
            best_score, best = score, assignment
    assert best is not None
    return best


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "training_data_v2")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "training_data_mobile")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", action="store_true", help="Atamaları hesapla, dosya oluşturma.")
    args = parser.parse_args()

    source, output = args.source.resolve(), args.output.resolve()
    with (source / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    if not source_rows:
        raise ValueError(f"Manifest boş: {source}")
    if output.exists() and not args.preview:
        raise FileExistsError(f"Çıktı zaten var; üzerine yazılmadı: {output}")

    product_names = sorted(PRODUCT_INFO)
    product_ids = {name: index for index, name in enumerate(product_names)}
    rotten_horizons: dict[str, tuple[int, str]] = {}
    for row in source_rows:
        if row["class"] != "Rotten":
            continue
        folder = row["source_folder"].replace("\\", "/")
        low, _ = age_interval(folder)
        if low is None:
            continue
        product = infer_product(folder)
        previous = rotten_horizons.get(product)
        if previous is not None and previous[0] != low:
            raise ValueError(f"Bir ürün için farklı Rotten başlangıç günleri var: {product}")
        rotten_horizons[product] = (low, folder)
    group_info: dict[str, dict] = {}
    family_to_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    source_path_by_file = {row["source_file"]: row["prepared_file"] for row in source_rows}
    for row in source_rows:
        folder = row["source_folder"].replace("\\", "/")
        product = infer_product(folder)
        freshness = row["class"]
        if freshness not in FRESHNESS:
            raise ValueError(f"Bilinmeyen tazelik sınıfı: {freshness}")
        family = family_key(row["source_file"])
        family_id = hashlib.sha256(f"{folder}|{family}".encode("utf-8")).hexdigest()[:16]
        key = f"{folder}|{family}"
        normalized = dict(row)
        normalized["source_folder"] = folder
        normalized["product_label"] = product
        normalized["product_id"] = product_ids[product]
        low, high = age_interval(folder)
        normalized["days_low"] = low
        normalized["days_high"] = high
        normalized["age_supervised"] = int(low is not None)
        normalized["family_id"] = family_id
        family_to_rows[(folder, family)].append(normalized)
        group_info[key] = {"folder": folder, "family": family, "product": product, "freshness": freshness,
                           "family_id": family_id, "rows": family_to_rows[(folder, family)]}
    assignments: dict[tuple[str, str], str] = {}
    families_by_folder: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for (folder, family), rows in family_to_rows.items():
        families_by_folder[folder][family] = rows
    for folder in sorted(families_by_folder):
        families = families_by_folder[folder]
        seed_value = int(hashlib.sha256(folder.encode("utf-8")).hexdigest()[:8], 16)
        local_assignment = split_families(families, args.seed + seed_value)
        for family, split in local_assignment.items():
            assignments[(folder, family)] = split

    output_rows = []
    group_rows = []
    for key, info in sorted(group_info.items()):
        folder, family = info["folder"], info["family"]
        split = assignments[(folder, family)]
        group_rows.append({"family_id": info["family_id"], "source_folder": folder,
                           "product_label": info["product"], "freshness": info["freshness"],
                           "split": split, "images": len(info["rows"])})
        for row in info["rows"]:
            ext = Path(row["prepared_file"]).suffix.lower()
            rel = Path("images") / split / f"{row['sha256']}{ext}"
            low, high = row["days_low"], row["days_high"]
            horizon = rotten_horizons.get(row["product_label"], (None, ""))[0]
            remaining_low = "" if low is None or horizon is None else max(0, horizon - high)
            remaining_high = "" if low is None or horizon is None else max(0, horizon - low)
            output_rows.append({
                "source_file": row["source_file"], "source_folder": folder, "class": row["class"],
                "product_id": row["product_id"], "product_label": row["product_label"],
                "product_name_en": PRODUCT_INFO[row["product_label"]][0],
                "product_name_tr": PRODUCT_INFO[row["product_label"]][1], "split": split,
                "prepared_file": rel.as_posix(), "sha256": row["sha256"], "bytes": row["bytes"],
                "days_low": "" if low is None else low, "days_high": "" if high is None else high,
                "days_mid": "" if low is None else round((low + high) / 2, 2),
                "rotten_start_day": "" if horizon is None else horizon,
                "remaining_days_low": remaining_low, "remaining_days_high": remaining_high,
                "age_supervised": row["age_supervised"], "family_id": info["family_id"],
            })

    freshness_counts = Counter((r["split"], r["class"]) for r in output_rows)
    product_counts = Counter((r["split"], r["product_label"]) for r in output_rows)
    age_counts = Counter((r["split"], r["product_label"]) for r in output_rows if r["age_supervised"])
    counts_rows = [{"split": split, "class": label, "images": freshness_counts[(split, label)]}
                   for split in SPLITS for label in FRESHNESS]
    product_count_rows = [{"split": split, "product_label": label, "images": product_counts[(split, label)]}
                          for split in SPLITS for label in product_names]
    age_count_rows = [{"split": split, "product_label": label, "age_labeled_images": age_counts[(split, label)]}
                      for split in SPLITS for label in product_names]

    if args.preview:
        print(f"Aile grupları: {len(group_rows):,}; görsel: {len(output_rows):,}; ürün sınıfı: {len(product_names)}")
        for split in SPLITS:
            total = sum(freshness_counts[(split, label)] for label in FRESHNESS)
            print(f"{split:10} toplam={total:>8,}; Fresh={freshness_counts[(split,'Fresh')]:>7,}; "
                  f"Semi={freshness_counts[(split,'Semi_Fresh')]:>5,}; Rotten={freshness_counts[(split,'Rotten')]:>7,}; "
                  f"ürün_türü={sum(product_counts[(split,p)]>0 for p in product_names):>2}")
        print("Validation'da bulunmayan ürün:", [p for p in product_names if product_counts[("validation", p)] == 0])
        print("Test'te bulunmayan ürün:", [p for p in product_names if product_counts[("test", p)] == 0])
        print("Yaş etiketi olan görüntü:", sum(age_counts.values()))
        return 0

    output.mkdir(parents=True)
    for row in output_rows:
        # Source file is the original path; training_data_v2 stores its copied
        # counterpart. Resolve it through the source manifest's prepared path.
        src = source / source_path_by_file[row["source_file"]]
        dest = output / row["prepared_file"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            src.hardlink_to(dest)
        except OSError:
            shutil.copyfile(src, dest)

    manifest_fields = ["source_file", "source_folder", "class", "product_id", "product_label", "product_name_en",
                       "product_name_tr", "split", "prepared_file", "sha256", "bytes", "days_low", "days_high",
                       "days_mid", "rotten_start_day", "remaining_days_low", "remaining_days_high", "age_supervised", "family_id"]
    write_csv(output / "manifest.csv", output_rows, manifest_fields)
    write_csv(output / "family_groups.csv", group_rows)
    write_csv(output / "class_counts.csv", counts_rows, ["split", "class", "images"])
    write_csv(output / "product_counts.csv", product_count_rows, ["split", "product_label", "images"])
    write_csv(output / "age_label_counts.csv", age_count_rows, ["split", "product_label", "age_labeled_images"])
    map_rows = [{"product_id": product_ids[slug], "product_label": slug,
                 "name_en": PRODUCT_INFO[slug][0], "name_tr": PRODUCT_INFO[slug][1]}
                for slug in product_names]
    write_csv(output / "product_labels.csv", map_rows)
    horizon_rows = [{"product_label": product, "name_en": PRODUCT_INFO[product][0],
                     "rotten_start_day": value[0], "source_folder": value[1],
                     "basis": "Gün aralığının ilk Rotten günü; yaklaşık referans sınırı"}
                    for product, value in sorted(rotten_horizons.items())]
    write_csv(output / "rotten_horizons.csv", horizon_rows)
    train_freshness = {label: freshness_counts[("train", label)] for label in FRESHNESS}
    total_fresh = sum(train_freshness.values())
    weights = [{"label": label, "train_images": train_freshness[label],
                "inverse_frequency_weight_mean_1": round(total_fresh / (len(FRESHNESS) * train_freshness[label]), 6)}
               for label in FRESHNESS]
    write_csv(output / "freshness_weights.csv", weights)
    train_products = {label: product_counts[("train", label)] for label in product_names}
    total_product = sum(train_products.values())
    pweights = [{"product_label": label, "train_images": train_products[label],
                 "inverse_frequency_weight_mean_1": round(total_product / (len(product_names) * train_products[label]), 6)}
                for label in product_names]
    write_csv(output / "product_weights.csv", pweights)
    (output / "labels.json").write_text(json.dumps({
        "product_labels": map_rows,
        "freshness_labels": list(FRESHNESS),
        "age_target": "elapsed_storage_days; interval midpoint from explicit folder range",
        "age_labeled_products": sorted({r["product_label"] for r in output_rows if r["age_supervised"]}),
        "remaining_days_method": "max(0, rotten_start_day - predicted_elapsed_days); reference estimate, not a guarantee",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# Mobil uygulama modeli için eğitim verisi\n\n"
        "Ürün türü klasör adlarından çıkarılmıştır; FreshOkara örneği görsel kontrolde bamya olduğu için Okra ile eşleştirildi. "
        "Grape/Grapes ve Bittermelon/Bitter Gourd adları birleştirildi.\n\n"
        "Aynı kaynak fotoğrafın `aug_N_` türevleri aynı bölmede tutuldu. Bölme `class_counts.csv` ve `product_counts.csv` ile denetlenebilir.\n\n"
        "Gün hedefi fotoğraf çekilene kadar depoda geçen gündür. `days_low`/`days_high` klasör aralığı, `days_mid` eğitim hedefidir. "
        "`rotten_horizons.csv` içindeki ilk Rotten günü referans kabul edilerek `remaining_days_low/high` türetilir; kalan ömür modeli doğrudan etiketlenmediğinden bu yaklaşık bir tahmindir. "
        "Gün aralığı olan yalnızca bazı ürünlerde gün tahmini verin.\n\n"
        "Görseller `images/<split>/<sha>.<ext>` altındadır. Çoklu görev veri yükleyicisi `manifest.csv` kullanmalıdır. Ham `data/`, `training_data/` ve `training_data_v2/` değiştirilmedi.\n",
        encoding="utf-8-sig")
    print(f"Hazırlandı: {output}; görüntü={len(output_rows):,}; aile grubu={len(group_rows):,}")
    print("Sınıf sayımları:")
    for row in counts_rows:
        print(f"  {row['split']:10} {row['class']:12} {row['images']:>8,}")
    print("Gün etiketi olan görüntü:", sum(age_counts.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
