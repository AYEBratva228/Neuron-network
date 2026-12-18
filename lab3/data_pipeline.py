"""Проверка PlantVillage, группировка дубликатов и воспроизводимое разбиение."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, TensorDataset


CLASSES = (
    "Pepper__bell___Bacterial_spot",
    "Potato___healthy",
    "Pepper__bell___healthy",
)
CLASS_LABELS = ("Перец, бактериальная пятнистость", "Картофель, здоровый", "Перец, здоровый")
SPLITS = ("train", "validation", "test")
PROPORTIONS = (0.70, 0.15, 0.15)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
HASH_DISTANCE = 4


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def group_images(hashes):
    """Ищем точные копии и близкие dHash. При ≤4 битах один из 5 сегментов совпадает."""
    parents = list(range(len(hashes)))
    exact = {}
    buckets = defaultdict(list)

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, (checksum, difference_hash) in enumerate(hashes):
        if checksum in exact:
            parents[index] = root(exact[checksum])
        else:
            exact[checksum] = index

        candidates = set()
        for band, (offset, width) in enumerate(((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))):
            key = band, (difference_hash >> offset) & ((1 << width) - 1)
            candidates.update(buckets[key])
            buckets[key].append(index)
        for previous in candidates:
            if (difference_hash ^ hashes[previous][1]).bit_count() <= HASH_DISTANCE:
                left, right = root(index), root(previous)
                parents[max(left, right)] = min(left, right)

    groups = defaultdict(list)
    for index in range(len(hashes)):
        groups[root(index)].append(index)
    return groups, len(exact)


def stratify_groups(groups, labels, seed):
    """Распределяем целые группы, минимизируя отклонения от долей по каждому классу."""
    totals = np.bincount(labels, minlength=len(CLASSES))
    if np.any(totals < len(SPLITS)):
        raise ValueError(f"Недостаточно изображений для разбиения: {totals.tolist()}")
    target = np.outer(PROPORTIONS, totals)
    counts = np.zeros_like(target)
    rng = np.random.default_rng(seed)
    ordered = rng.permutation(list(groups)).tolist()
    ordered.sort(key=lambda group: len(groups[group]), reverse=True)
    assigned = {}
    for group in ordered:
        members = groups[group]
        addition = np.bincount(labels[members], minlength=len(CLASSES))
        delta = ((2 * (counts - target) + addition) * addition / target).sum(axis=1)
        split = int(np.argmin(delta + rng.random(len(SPLITS)) * 1e-10))
        counts[split] += addition
        assigned[group] = SPLITS[split]
    if np.any(counts == 0):
        raise ValueError(f"В части выборки отсутствует класс: {counts.astype(int).tolist()}")
    return assigned, counts.astype(int)


def prepare(data_root, output, size, seed):
    paths = []
    hashes = []
    images = []
    labels = []
    rejected = []
    for label, directory in enumerate(CLASSES):
        class_root = data_root / directory
        if not class_root.is_dir():
            raise FileNotFoundError(f"Нет папки класса: {class_root}")
        for path in sorted(class_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            relative = path.relative_to(data_root).as_posix()
            try:
                with Image.open(path) as source:
                    source.verify()
                with Image.open(path) as source:
                    rgb = ImageOps.exif_transpose(source).convert("RGB")
                    checksum = hashlib.sha256(f"{rgb.size}|".encode() + rgb.tobytes()).hexdigest()
                    thumbnail = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
                    bits = np.packbits((thumbnail[:, 1:] > thumbnail[:, :-1]).ravel())
                    difference_hash = int.from_bytes(bits.tobytes(), "big")
                    resized = np.array(rgb.resize((size, size), Image.Resampling.BILINEAR))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                rejected.append(dict(file=relative, reason=str(error)))
                continue
            paths.append(relative)
            hashes.append((checksum, difference_hash))
            images.append(resized)
            labels.append(label)
    labels = np.array(labels, dtype=np.int64)
    groups, unique = group_images(hashes)
    assigned, counts = stratify_groups(groups, labels, seed)
    records = [None] * len(paths)
    conflicting = []
    for group, members in groups.items():
        if len(set(labels[members])) > 1:
            conflicting.extend(paths[index] for index in members)
        for index in members:
            records[index] = dict(
                file=paths[index], label=int(labels[index]), group=group, split=assigned[group],
            )
    write_csv(output / "splits.csv", records)
    summary = dict(
        class_folders=CLASSES, split_counts=dict(zip(SPLITS, counts.tolist())),
        corrupted=rejected, exact_duplicates=len(paths) - unique, groups=len(groups),
        groups_with_duplicates=sum(len(members) > 1 for members in groups.values()),
        largest_group=max(map(len, groups.values())), cross_label_group_files=conflicting,
        dhash_threshold=HASH_DISTANCE,
    )
    write_json(output / "data_summary.json", summary)

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASSES), 5, figsize=(11, 6.7), layout="constrained")
    for label, row in enumerate(axes):
        training_examples = [
            index for index, record in enumerate(records)
            if record["label"] == label and record["split"] == "train"
        ]
        distinct_groups = list({records[index]["group"]: index for index in training_examples}.values())
        candidates = distinct_groups if len(distinct_groups) >= 5 else training_examples
        for ax, index in zip(row, rng.choice(candidates, min(5, len(candidates)), replace=False)):
            ax.imshow(images[index])
            ax.set_title(Path(paths[index]).stem[:12], fontsize=8)
        row[0].set_ylabel(f"Класс {label}")
        for ax in row:
            ax.set(xticks=[], yticks=[])
    fig.suptitle("Примеры изображений из обучающей выборки")
    fig.savefig(output / "class_examples.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(range(len(CLASSES)), counts.sum(axis=0), tick_label=CLASS_LABELS)
    ax.tick_params(axis="x", labelrotation=12)
    ax.set_ylabel("Изображения")
    ax.set_title("Распределение по классам")
    fig.savefig(output / "class_balance.png", dpi=150)
    plt.close(fig)
    return torch.from_numpy(np.stack(images)), torch.from_numpy(labels), records


def make_loaders(images, labels, records, batch_size, seed, device, binary):
    loaders = {}
    for split in SPLITS:
        indices = [
            index for index, rec in enumerate(records)
            if rec["split"] == split and (not binary or rec["label"] < 2)
        ]
        dataset = TensorDataset(images[indices], labels[indices])
        loaders[split] = DataLoader(
            dataset, batch_size=batch_size, shuffle=split == "train",
            generator=torch.Generator().manual_seed(seed), num_workers=0,
            pin_memory=device.type == "cuda",
        )
    return loaders
