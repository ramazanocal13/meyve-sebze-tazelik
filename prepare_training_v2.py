"""Create a training-ready, source-folder-grouped dataset without altering inputs."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


CLASSES = ("Fresh", "Semi_Fresh", "Rotten")
SPLITS = ("train", "validation", "test")
RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"source_file", "source_folder", "class", "prepared_file", "sha256", "bytes"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest eksik veya boş: {path}")
    return rows


def image_is_readable(path: Path) -> tuple[bool, int | None, int | None, str, str]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            fmt = image.format or "unknown"
            image.load()
        return True, width, height, fmt, ""
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        return False, None, None, "", f"{type(exc).__name__}: {exc}"


def objective(counts: list[int], targets: list[float]) -> float:
    return sum(((count - target) / max(target, 1.0)) ** 2 for count, target in zip(counts, targets))


def assign_groups(groups: dict[str, list[dict[str, str]]], seed: int) -> dict[str, str]:
    """Assign whole source folders to splits, minimizing per-class ratio error."""
    if len(groups) < 3:
        raise ValueError(f"Bir sınıfta en az 3 kaynak klasörü gerekli; bulundu: {len(groups)}")
    total = sum(len(rows) for rows in groups.values())
    targets = [total * RATIOS[split] for split in SPLITS]
    best_assignment: dict[str, str] | None = None
    best_score = float("inf")

    # Multiple deterministic starts reduce the chance that a large folder
    # traps the greedy allocator in a poor 80/10/10 approximation.
    for attempt in range(100):
        rng = random.Random(seed + attempt)
        items = list(groups.items())
        rng.shuffle(items)
        items.sort(key=lambda item: len(item[1]), reverse=True)
        counts = [0, 0, 0]
        group_counts = [0, 0, 0]
        assignment: dict[str, str] = {}

        for index, (group_name, rows) in enumerate(items):
            remaining = len(items) - index
            empty = [i for i, n in enumerate(group_counts) if n == 0]
            candidates = empty if remaining <= len(empty) else list(range(3))
            options = []
            for split_index in candidates:
                trial = counts.copy()
                trial[split_index] += len(rows)
                options.append((objective(trial, targets), rng.random(), split_index))
            _, _, chosen = min(options)
            counts[chosen] += len(rows)
            group_counts[chosen] += 1
            assignment[group_name] = SPLITS[chosen]

        # Improve with the best one-folder move or two-folder swap. Swaps let
        # a large source folder trade places with several smaller folders.
        while True:
            current_score = objective(counts, targets)
            best_score_here = current_score
            best_action = None
            names = list(assignment)
            rng.shuffle(names)

            for group_name in names:
                old_index = SPLITS.index(assignment[group_name])
                if group_counts[old_index] <= 1:
                    continue
                size = len(groups[group_name])
                for new_index in range(3):
                    if new_index == old_index:
                        continue
                    trial = counts.copy()
                    trial[old_index] -= size
                    trial[new_index] += size
                    candidate_score = objective(trial, targets)
                    if candidate_score + 1e-12 < best_score_here:
                        best_score_here = candidate_score
                        best_action = ("move", group_name, old_index, new_index, trial)

            for left_index, left_name in enumerate(names):
                left_split = SPLITS.index(assignment[left_name])
                left_size = len(groups[left_name])
                for right_name in names[left_index + 1:]:
                    right_split = SPLITS.index(assignment[right_name])
                    if left_split == right_split:
                        continue
                    right_size = len(groups[right_name])
                    trial = counts.copy()
                    trial[left_split] += right_size - left_size
                    trial[right_split] += left_size - right_size
                    candidate_score = objective(trial, targets)
                    if candidate_score + 1e-12 < best_score_here:
                        best_score_here = candidate_score
                        best_action = ("swap", left_name, right_name, left_split, right_split, trial)

            if best_action is None:
                break
            if best_action[0] == "move":
                _, group_name, old_index, new_index, counts = best_action
                group_counts[old_index] -= 1
                group_counts[new_index] += 1
                assignment[group_name] = SPLITS[new_index]
            else:
                _, left_name, right_name, left_split, right_split, counts = best_action
                assignment[left_name], assignment[right_name] = SPLITS[right_split], SPLITS[left_split]

        score = objective(counts, targets)
        if score < best_score:
            best_score = score
            best_assignment = assignment

    assert best_assignment is not None
    return best_assignment


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def repartition_existing(output: Path, seed: int) -> None:
    """Reassign existing v2 files by source folder without rescanning or recopying them."""
    manifest_path = output / "manifest.csv"
    rows = read_manifest(manifest_path)
    groups_by_class: dict[str, dict[str, list[dict[str, str]]]] = {label: defaultdict(list) for label in CLASSES}
    folder_labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        folder = row["source_folder"].replace("\\", "/")
        label = row["class"]
        if label not in CLASSES:
            raise ValueError(f"Bilinmeyen sınıf: {label}")
        folder_labels[folder].add(label)
        groups_by_class[label][folder].append(row)
    mixed = {folder: labels for folder, labels in folder_labels.items() if len(labels) > 1}
    if mixed:
        raise ValueError(f"Birden fazla sınıf içeren kaynak klasörleri bulundu: {list(mixed.items())[:5]}")

    assignments: dict[str, str] = {}
    for class_index, label in enumerate(CLASSES):
        assignments.update(assign_groups(groups_by_class[label], seed + class_index * 10000))

    root = output.resolve()
    staging = root / ".repartition_staging"
    if staging.exists():
        raise FileExistsError(f"Önceki taşıma çalışma klasörü zaten var: {staging}")

    updated_rows: list[dict] = []
    moves: list[tuple[Path, Path, Path]] = []
    new_targets: set[str] = set()
    seen_hashes: set[str] = set()
    for index, row in enumerate(rows):
        split = assignments[row["source_folder"].replace("\\", "/")]
        old_rel = Path(row["prepared_file"])
        new_rel = Path(split) / row["class"] / old_rel.name
        if old_rel.is_absolute() or ".." in old_rel.parts or len(old_rel.parts) != 3:
            raise ValueError("Manifestte kaynak klasörü dışına çıkan dosya yolu bulundu.")
        digest = row["sha256"].lower()
        if digest in seen_hashes:
            raise ValueError(f"Manifestte yinelenen SHA-256 bulundu: {digest}")
        seen_hashes.add(digest)
        old_path = root / old_rel
        new_path = root / new_rel
        new_rel_text = new_rel.as_posix()
        if new_rel_text in new_targets:
            raise ValueError(f"Yeni bölmede yinelenen dosya hedefi: {new_rel_text}")
        new_targets.add(new_rel_text)
        updated = dict(row)
        updated["source_folder"] = row["source_folder"].replace("\\", "/")
        updated["split"] = split
        updated["prepared_file"] = new_rel.as_posix()
        updated_rows.append(updated)
        if old_path != new_path:
            if not old_path.is_file():
                raise FileNotFoundError(f"Manifestteki görsel bulunamadı: {old_path}")
            moves.append((old_path, new_path, root / ".repartition_staging" / f"{index:06d}_{old_rel.name}"))

    move_sources = {old for old, _, _ in moves}
    for _, target, _ in moves:
        if target.exists() and target not in move_sources:
            raise FileExistsError(f"Yeni dosya hedefi başka bir görselle dolu: {target}")

    counts = Counter((row["split"], row["class"]) for row in updated_rows)
    class_counts = [{"split": split, "class": label, "images": counts[(split, label)]}
                    for split in SPLITS for label in CLASSES]
    train_counts = {label: counts[("train", label)] for label in CLASSES}
    total_train = sum(train_counts.values())
    weights = [{"class": label, "train_images": train_counts[label],
                "inverse_frequency_weight_mean_1": round(total_train / (len(CLASSES) * train_counts[label]), 6)}
               for label in CLASSES]
    assignment_rows = []
    for folder, split in sorted(assignments.items()):
        group_rows = groups_by_class[next(iter(folder_labels[folder]))][folder]
        assignment_rows.append({"source_folder": folder, "class": group_rows[0]["class"], "split": split, "images": len(group_rows)})

    manifest_fields = ["source_file", "source_folder", "class", "split", "prepared_file", "sha256", "bytes", "width", "height", "image_format"]
    staged_metadata = [
        (root / ".manifest.repartition.tmp.csv", root / "manifest.csv", updated_rows, manifest_fields),
        (root / ".class_counts.repartition.tmp.csv", root / "class_counts.csv", class_counts, ["split", "class", "images"]),
        (root / ".class_weights.repartition.tmp.csv", root / "class_weights.csv", weights, None),
        (root / ".source_folder_assignment.repartition.tmp.csv", root / "source_folder_assignment.csv", assignment_rows, None),
    ]
    for temp_path, _, data, fields in staged_metadata:
        write_csv(temp_path, data, fields)

    staging.mkdir()
    moved: list[tuple[Path, Path, Path]] = []
    try:
        for old_path, new_path, temp_path in moves:
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            old_path.replace(temp_path)
            moved.append((old_path, new_path, temp_path))
        for old_path, new_path, temp_path in moved:
            new_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.replace(new_path)
        for temp_path, target_path, _, _ in staged_metadata:
            temp_path.replace(target_path)
    except Exception:
        for old_path, new_path, temp_path in reversed(moved):
            current = new_path if new_path.exists() else temp_path
            if current.exists():
                old_path.parent.mkdir(parents=True, exist_ok=True)
                current.replace(old_path)
        for temp_path, _, _, _ in staged_metadata:
            if temp_path.exists():
                temp_path.unlink()
        if staging.exists():
            staging.rmdir()
        raise
    staging.rmdir()

    print(f"Bölmeler güncellendi: {root}")
    print(f"Kaynak klasörü tek bölmede tutuldu; taşınan görsel: {len(moves):,}")
    for row in class_counts:
        print(f"  {row['split']:10} {row['class']:12} {row['images']:>8,}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "training_data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "training_data_v2")
    parser.add_argument("--repartition-existing", action="store_true",
                        help="Mevcut v2 görsellerini yeniden taramadan kaynak klasörlerine göre yeniden böl.")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    manifest_path = source / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Kaynak manifest bulunamadı: {manifest_path}")
    if args.repartition_existing:
        if not output.is_dir():
            raise FileNotFoundError(f"Yeniden bölünecek çıktı klasörü bulunamadı: {output}")
        repartition_existing(output, args.seed)
        return 0
    if output.exists():
        raise FileExistsError(f"Çıktı zaten var; üzerine yazılmadı: {output}")

    rows = read_manifest(manifest_path)
    valid_rows: list[dict[str, str]] = []
    bad_rows: list[dict[str, str]] = []
    quality_rows: list[dict] = []
    seen_hashes: set[str] = set()

    print(f"Görseller açılabilirlik ve grup bilgisi için taranıyor: {len(rows):,}", flush=True)
    for index, row in enumerate(rows, 1):
        label = row["class"]
        if label not in CLASSES:
            bad_rows.append({"source_file": row["source_file"], "reason": f"Bilinmeyen sınıf: {label}"})
            continue
        rel = Path(row["prepared_file"])
        image_path = (source / rel).resolve()
        if not image_path.is_relative_to(source) or not image_path.is_file():
            bad_rows.append({"source_file": row["source_file"], "reason": "Hazırlanmış görsel bulunamadı veya kaynak dışı yol."})
            continue
        ok, width, height, fmt, reason = image_is_readable(image_path)
        if not ok:
            bad_rows.append({"source_file": row["source_file"], "prepared_file": row["prepared_file"], "reason": reason})
            continue
        digest = row["sha256"].lower()
        if digest in seen_hashes:
            bad_rows.append({"source_file": row["source_file"], "prepared_file": row["prepared_file"], "reason": "Manifestte yinelenen SHA-256; ikinci kopya dışarıda bırakıldı."})
            continue
        seen_hashes.add(digest)
        normalized = dict(row)
        normalized["source_folder"] = row["source_folder"].replace("\\", "/")
        normalized["width"] = width
        normalized["height"] = height
        normalized["image_format"] = fmt
        valid_rows.append(normalized)
        quality_rows.append({
            "source_file": row["source_file"], "class": label, "source_folder": normalized["source_folder"],
            "width": width, "height": height, "image_format": fmt,
            "low_resolution_flag": int(min(width, height) < 64),
        })
        if index % 10000 == 0:
            print(f"  {index:,}/{len(rows):,} tarandı", flush=True)

    if not valid_rows:
        raise ValueError("Açılabilir ve benzersiz görsel kalmadı.")

    # Keep every source folder in exactly one split. A folder crossing class
    # labels is ambiguous for this split rule, so stop instead of leaking it.
    folder_labels: dict[str, set[str]] = defaultdict(set)
    groups_by_class: dict[str, dict[str, list[dict[str, str]]]] = {c: defaultdict(list) for c in CLASSES}
    for row in valid_rows:
        folder = row["source_folder"]
        folder_labels[folder].add(row["class"])
        groups_by_class[row["class"]][folder].append(row)
    mixed = {folder: labels for folder, labels in folder_labels.items() if len(labels) > 1}
    if mixed:
        raise ValueError(f"Birden fazla sınıf içeren kaynak klasörleri bulundu: {list(mixed.items())[:5]}")

    assignments: dict[str, str] = {}
    for class_index, label in enumerate(CLASSES):
        if not groups_by_class[label]:
            raise ValueError(f"Temiz veride sınıf kalmadı: {label}")
        assignments.update(assign_groups(groups_by_class[label], args.seed + class_index * 10000))

    # Fresh output tree: safe to keep the existing raw data and old split intact.
    output.mkdir(parents=True)
    output_manifest: list[dict] = []
    copied = 0
    for row in valid_rows:
        split = assignments[row["source_folder"]]
        relative = Path(split) / row["class"] / Path(row["prepared_file"]).name
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / row["prepared_file"], destination)
        output_manifest.append({
            "source_file": row["source_file"], "source_folder": row["source_folder"], "class": row["class"],
            "split": split, "prepared_file": relative.as_posix(), "sha256": row["sha256"],
            "bytes": row["bytes"], "width": row["width"], "height": row["height"], "image_format": row["image_format"],
        })
        copied += 1
        if copied % 10000 == 0:
            print(f"  {copied:,}/{len(valid_rows):,} kopyalandı", flush=True)

    manifest_fields = ["source_file", "source_folder", "class", "split", "prepared_file", "sha256", "bytes", "width", "height", "image_format"]
    write_csv(output / "manifest.csv", output_manifest, manifest_fields)
    write_csv(output / "corrupt_or_excluded.csv", bad_rows, ["source_file", "prepared_file", "reason"])
    write_csv(output / "image_quality.csv", quality_rows)

    counts = Counter((r["split"], r["class"]) for r in output_manifest)
    class_counts = [{"split": split, "class": label, "images": counts[(split, label)]} for split in SPLITS for label in CLASSES]
    write_csv(output / "class_counts.csv", class_counts, ["split", "class", "images"])
    folder_rows = []
    for folder, split in sorted(assignments.items()):
        group_rows = [r for r in valid_rows if r["source_folder"] == folder]
        folder_rows.append({"source_folder": folder, "class": group_rows[0]["class"], "split": split, "images": len(group_rows)})
    write_csv(output / "source_folder_assignment.csv", folder_rows)

    train_counts = {label: counts[("train", label)] for label in CLASSES}
    total_train = sum(train_counts.values())
    weights = [{"class": label, "train_images": train_counts[label],
                "inverse_frequency_weight_mean_1": round(total_train / (len(CLASSES) * train_counts[label]), 6)}
               for label in CLASSES]
    write_csv(output / "class_weights.csv", weights)

    # Carry forward the original preparation audit trail.
    for name in ("duplicates.csv", "label_conflicts.csv", "excluded.csv"):
        old = source / name
        if old.is_file():
            shutil.copyfile(old, output / name)

    with (output / "README.md").open("w", encoding="utf-8-sig", newline="") as f:
        f.write(
                "# Eğitim verisi v2\n\n"
                "Bu sürüm `training_data/manifest.csv` temel alınarak üretildi. Ham `data/` ve önceki `training_data/` değiştirilmedi.\n\n"
                "## Hazırlama\n\n"
                "- Görseller PIL ile açılıp tam çözümlenerek denetlendi; okunamayanlar `corrupt_or_excluded.csv` içinde kayıtlı.\n"
                "- Aynı SHA-256 değerine sahip ikinci kopya varsa dışarıda bırakıldı.\n"
                "- Aynı kaynak klasöründeki bütün görseller aynı bölmede tutuldu; klasör ataması `source_folder_assignment.csv` içindedir.\n"
                "- Bölmeler yaklaşık 80/10/10 hedefiyle oluşturuldu. Klasör grupları nedeniyle gerçek oranlar `class_counts.csv` üzerinden değerlendirilmelidir.\n"
                "- Dosyalar RGB'ye çevrilmedi veya yeniden boyutlandırılmadı; bunları eğitim yükleyicisinde yapın.\n\n"
                "## Eğitim notu\n\n"
                "Sınıflar dengesizdir. `class_weights.csv` ters sınıf sıklığı ağırlıklarını verir; eğitimde bu ağırlıkları veya dengeli örnekleyiciyi kullanın. Validation/test üzerinde veri artırma yapmayın. Başarıyı macro-F1 ve sınıf başına recall ile raporlayın.\n\n"
                "Sınıflar: `Fresh`, `Semi_Fresh`, `Rotten`. Görseller `train/<class>`, `validation/<class>`, `test/<class>` dizinlerindedir ve ImageFolder benzeri yükleyicilerle kullanılabilir.\n"
        )

    print(f"Tamamlandı: {output}")
    print(f"Kullanılan görsel: {len(output_manifest):,}; açılmayan/tekrar dışlanan: {len(bad_rows):,}")
    print("Sınıf ve bölme sayımları:")
    for row in class_counts:
        print(f"  {row['split']:10} {row['class']:12} {row['images']:>8,}")
    print(f"Kaynak klasörü: {len(assignments):,}; bölmeler arasında dağılan kaynak klasörü: 0")
    print("Düşük çözünürlük işaretli görsel (<64 px kısa kenar): " + str(sum(q["low_resolution_flag"] for q in quality_rows)))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"HATA: {error}", file=sys.stderr)
        raise
