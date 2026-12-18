"""Запуск всех экспериментов лабораторной № 3."""

import argparse
import math
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib
import numpy as np
import PIL
import sklearn
import torch
import torchvision
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from data_pipeline import CLASS_LABELS, CLASSES, make_loaders, prepare, write_csv, write_json

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
IMAGENET_WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1


@dataclass(frozen=True)
class Experiment:
    name: str
    optimizer: str
    lr: float
    dropout: float
    filters: tuple = ()
    augment: bool = False
    unfreeze: int = 0

    @property
    def binary(self):
        return bool(self.filters)

    @property
    def architecture(self):
        if self.binary:
            blocks = " → ".join(map(str, self.filters))
            return f"CNN {blocks}, Conv/BatchNorm/ReLU/Pool, GAP, Dense 64/1"
        return "MobileNetV3-Small, ImageNet, GAP, Dense 3"


BINARY_EXPERIMENTS = (
    Experiment("cnn_baseline", "Adam", 0.001, 0.0, (24, 48)),
    Experiment("cnn_deep", "Adam", 0.001, 0.0, (24, 48, 96)),
    Experiment("cnn_dropout", "Adam", 0.001, 0.35, (24, 48, 96)),
    Experiment("cnn_sgd", "SGD", 0.025, 0.35, (24, 48, 96)),
)
FROZEN = Experiment("mobilenet_frozen", "Adam", 0.001, 0.2)
FINE_TUNED = replace(FROZEN, name="mobilenet_fine_tuned", lr=0.0001, unfreeze=4)


class GlobalAveragePool(nn.Module):
    def forward(self, images):
        return images.mean(dim=(-2, -1), keepdim=True)


class BinaryCNN(nn.Sequential):
    def __init__(self, filters, dropout):
        blocks = []
        channels = 3
        for index, filters_out in enumerate(filters):
            blocks.extend((
                nn.Conv2d(channels, filters_out, 3, stride=2 if index == 0 else 1, padding=1, bias=False),
                nn.BatchNorm2d(filters_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ))
            channels = filters_out
        super().__init__(
            *blocks, GlobalAveragePool(), nn.Flatten(),
            nn.Linear(channels, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )


class TransferCNN(nn.Module):
    def __init__(self, dropout, pretrained):
        super().__init__()
        base = mobilenet_v3_small(weights=IMAGENET_WEIGHTS if pretrained else None)
        self.features = base.features
        self.pool = GlobalAveragePool()
        # Усреднение эквивалентно AdaptiveAvgPool2d(1) и имеет детерминированный backward в CUDA.
        for layer in self.features.modules():
            if isinstance(getattr(layer, "avgpool", None), nn.AdaptiveAvgPool2d):
                layer.avgpool = GlobalAveragePool()
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(base.classifier[0].in_features, 3),
        )
        self.unfreeze = 0

    def set_trainable(self, unfreeze):
        self.unfreeze = unfreeze
        for index, block in enumerate(self.features):
            block.requires_grad_(index >= len(self.features) - unfreeze)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for block in list(self.features)[:len(self.features) - self.unfreeze]:
                block.eval()
            # Даже в размороженных блоках оставляем ImageNet-статистики BatchNorm.
            for layer in self.features.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        return self

    def forward(self, images):
        return self.head(self.pool(self.features(images)))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def augment_batch(images):
    """Поворот до 12°, отражение, масштаб 0,92–1,08 и сдвиг до 5%."""
    draws = torch.rand((len(images), 5), device=images.device)
    angle = (2 * draws[:, 0] - 1) * math.radians(12)
    scale = 0.92 + 0.16 * draws[:, 1]
    flip = torch.where(draws[:, 2] < 0.5, -1.0, 1.0)
    shift = (draws[:, 3:] - 0.5) * 0.2
    cosine = angle.cos() / scale
    sine = angle.sin() / scale
    theta = torch.stack(
        (cosine * flip, -sine, shift[:, 0], sine * flip, cosine, shift[:, 1]), dim=1,
    ).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)


def preprocess(images, device, binary, augment):
    images = images.to(device, non_blocking=True).permute(0, 3, 1, 2)
    if not binary:
        return IMAGENET_PREPROCESS(images).contiguous(memory_format=torch.channels_last)
    if images.shape[-1] != 224:
        images = F.interpolate(images.float(), (224, 224), mode="bilinear", align_corners=False)
    images = images.float().div_(255)
    if augment:
        images = augment_batch(images)
    return images.contiguous(memory_format=torch.channels_last)


IMAGENET_PREPROCESS = IMAGENET_WEIGHTS.transforms()


def make_model(spec, device, pretrained=False):
    if spec.binary:
        model = BinaryCNN(spec.filters, spec.dropout)
    else:
        model = TransferCNN(spec.dropout, pretrained)
        model.set_trainable(spec.unfreeze)
    return model.to(device, memory_format=torch.channels_last)


def make_loss(labels, binary, device):
    counts = torch.bincount(labels).to(device, dtype=torch.float32)
    if binary:
        weight = (counts[0] / counts[1]).reshape(1)
        return nn.BCEWithLogitsLoss(pos_weight=weight), weight.tolist()
    weights = counts.sum() / (len(counts) * counts)
    return nn.CrossEntropyLoss(weight=weights), weights.tolist()


def run_epoch(model, loader, loss_fn, device, binary, optimizer=None, scaler=None, augment=False):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_weight = 0.0
    correct = 0
    for images, labels in loader:
        images = preprocess(images, device, binary, augment)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            if binary:
                logits = logits.squeeze(1)
                loss = loss_fn(logits, labels.float())
                batch_weight = len(labels)
                predicted = logits >= 0
            else:
                loss = loss_fn(logits, labels)
                batch_weight = float(loss_fn.weight[labels].sum())
                predicted = logits.argmax(dim=1)
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.detach()) * batch_weight
        total_weight += batch_weight
        correct += int((predicted == labels).sum())
    return total_loss / total_weight, correct / len(loader.dataset)


def fit(spec, loaders, args, device, loss_fn, loss_weights, model=None):
    seed_all(args.seed)
    if model is None:
        model = make_model(spec, device, pretrained=not spec.binary)
    else:
        model.set_trainable(spec.unfreeze)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if spec.optimizer == "SGD":
        optimizer = torch.optim.SGD(params, lr=spec.lr, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(params, lr=spec.lr)
    # Новый optimizer после изменения requires_grad включает размороженные параметры.
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    checkpoint = args.weights / f"{spec.name}.pt"
    best_loss = math.inf
    best_epoch = 0
    start = time.perf_counter()
    epochs = args.cnn_epochs if spec.binary else args.transfer_epochs
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, loaders["train"], loss_fn, device, spec.binary, optimizer, scaler, spec.augment,
        )
        val_loss, val_acc = run_epoch(model, loaders["validation"], loss_fn, device, spec.binary)
        if not math.isfinite(val_loss):
            raise RuntimeError(f"{spec.name}: некорректный val_loss на эпохе {epoch}")
        history.append(dict(
            epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
            train_accuracy=train_acc, validation_accuracy=val_acc,
        ))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save({"spec": asdict(spec), "model": model.state_dict(), "epoch": epoch}, checkpoint)
        print(
            f"{spec.name:24} {epoch:2}/{epochs} loss={train_loss:.4f}/{val_loss:.4f} "
            f"accuracy={train_acc:.3f}/{val_acc:.3f}", flush=True,
        )
        if epoch - best_epoch >= args.patience:
            break
    seconds = time.perf_counter() - start
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
    write_csv(args.output / f"{spec.name}_history.csv", history)
    plot_history(args.output / f"{spec.name}_history.png", spec.name, history)
    record = dict(
        experiment=spec.name, architecture=spec.architecture, filters="/".join(map(str, spec.filters)),
        dropout=spec.dropout, optimizer=spec.optimizer, learning_rate=spec.lr,
        batch_size=args.batch_size, input_size="224x224 RGB", epochs_planned=epochs,
        epochs_completed=len(history), best_epoch=best_epoch, best_val_loss=best_loss,
        best_val_accuracy=history[best_epoch - 1]["validation_accuracy"], train_seconds=round(seconds, 2),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in params), unfreeze_blocks=spec.unfreeze,
        augmentation=spec.augment, loss_weights="/".join(f"{w:.6f}" for w in loss_weights),
    )
    write_json(args.output / f"{spec.name}_training.json", record)
    return model, record


def plot_history(path, name, history):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "validation"):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history], marker=".", label=split)
        ax.set(xlabel="Эпоха", ylabel=metric.capitalize())
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(name)
    fig.savefig(path, dpi=140)
    plt.close(fig)


@torch.inference_mode()
def evaluate(spec, model, loader, output, device):
    model.eval()
    truth = []
    probabilities = []
    for images, labels in loader:
        logits = model(preprocess(images, device, spec.binary, False))
        scores = logits.squeeze(1).sigmoid() if spec.binary else logits.softmax(dim=1)
        probabilities.append(scores.cpu().numpy())
        truth.append(labels.numpy())
    truth = np.concatenate(truth)
    probabilities = np.concatenate(probabilities)
    predicted = (probabilities >= 0.5).astype(int) if spec.binary else probabilities.argmax(axis=1)
    labels = list(range(2 if spec.binary else 3))
    precision, recall, f1, supports = precision_recall_fscore_support(
        truth, predicted, labels=labels, average=None, zero_division=0,
    )
    record = dict(
        experiment=spec.name, task="binary" if spec.binary else "multiclass",
        accuracy=accuracy_score(truth, predicted), macro_precision=precision.mean(),
        macro_recall=recall.mean(), macro_f1=f1.mean(),
        precision_positive=float(precision[1]) if spec.binary else None,
        recall_positive=float(recall[1]) if spec.binary else None,
        f1_positive=float(f1[1]) if spec.binary else None, roc_auc=None,
    )
    rows = [
        dict(label=label, name=CLASS_LABELS[label], precision=p, recall=r, f1=f, support=int(n))
        for label, p, r, f, n in zip(labels, precision, recall, f1, supports)
    ]
    rows.append(dict(
        label="macro", name="macro-average", precision=precision.mean(), recall=recall.mean(),
        f1=f1.mean(), support=len(truth),
    ))
    write_csv(output / f"{spec.name}_classification.csv", rows)

    matrix = confusion_matrix(truth, predicted, labels=labels)
    fig, ax = plt.subplots(figsize=(5.3, 4.5), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set(title=spec.name, xlabel="Предсказанный класс", ylabel="Истинный класс")
    fig.savefig(output / f"{spec.name}_confusion.png", dpi=140)
    plt.close(fig)
    write_csv(output / f"{spec.name}_confusion.csv", (
        dict(true_label=label, **{f"pred_{pred}": int(matrix[label, pred]) for pred in labels})
        for label in labels
    ))

    if spec.binary:
        record["roc_auc"] = roc_auc_score(truth, probabilities)
        fpr, tpr, thresholds = roc_curve(truth, probabilities)
        fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
        ax.plot(fpr, tpr, label=f"AUC = {record['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set(title=f"{spec.name}, положительный класс 1", xlabel="FPR", ylabel="TPR")
        ax.legend(loc="lower right")
        fig.savefig(output / f"{spec.name}_roc.png", dpi=140)
        plt.close(fig)
        write_csv(output / f"{spec.name}_roc.csv", (
            dict(fpr=x, tpr=y, threshold=t) for x, y, t in zip(fpr, tpr, thresholds)
        ))
    return record


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "archive (1)" / "PlantVillage")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--weights", type=Path, default=HERE / "weights")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cnn-epochs", type=int, default=12)
    parser.add_argument("--transfer-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    for name in ("batch_size", "cnn_epochs", "transfer_epochs", "patience"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def main():
    args = parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA запрошена, но недоступна")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    args.weights.mkdir(parents=True, exist_ok=True)
    environment = dict(
        seed=args.seed, python=platform.python_version(), os=platform.platform(),
        cpu=os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        logical_threads=os.cpu_count(), torch_threads=torch.get_num_threads(),
        device=str(device), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
        pillow=PIL.__version__, scikit_learn=sklearn.__version__, matplotlib=matplotlib.__version__,
        batch_size=args.batch_size, early_stopping_patience=args.patience, classes=CLASSES,
        imagenet_weights=IMAGENET_WEIGHTS.name,
    )
    write_json(args.output / "environment.json", environment)
    print(f"Подготовка данных: {args.data} | {device}", flush=True)
    images, labels, records = prepare(args.data, args.output, 256, args.seed)
    training_rows = []
    specifications = []
    loaders_by_task = {}
    for binary in (True, False):
        loaders_by_task[binary] = make_loaders(
            images, labels, records, args.batch_size, args.seed, device, binary,
        )
    del images, labels

    def train_experiment(spec, starts_from=None):
        loaders = loaders_by_task[spec.binary]
        # Пересоздаём RNG перестановок, чтобы эксперименты получали одинаковый порядок train.
        loaders["train"].generator.manual_seed(args.seed)
        loss_fn, loss_weights = make_loss(loaders["train"].dataset.tensors[1], spec.binary, device)
        model, row = fit(spec, loaders, args, device, loss_fn, loss_weights, starts_from)
        specifications.append(spec)
        training_rows.append(row)
        write_csv(args.output / "experiments.csv", training_rows)
        return model

    for spec in BINARY_EXPERIMENTS:
        train_experiment(spec)
    base = min(zip(BINARY_EXPERIMENTS, training_rows), key=lambda pair: pair[1]["best_val_loss"])[0]
    train_experiment(replace(base, name="cnn_augmented", augment=True))
    binary_best = min(training_rows, key=lambda row: row["best_val_loss"])["experiment"]
    frozen_model = train_experiment(FROZEN)
    train_experiment(FINE_TUNED, frozen_model)

    # Только теперь выбор моделей зафиксирован и начинается отложенная тестовая оценка.
    preferred_transfer = min(training_rows[-2:], key=lambda row: row["best_val_loss"])["experiment"]
    write_json(args.output / "selection.json", dict(
        criterion="minimum validation loss", augmentation_base=base.name, best_binary=binary_best,
        best_multiclass=preferred_transfer, saved_multiclass=[FROZEN.name, FINE_TUNED.name],
    ))
    evaluation = []
    for spec in specifications:
        model = make_model(spec, device)
        checkpoint = args.weights / f"{spec.name}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
        row = evaluate(spec, model, loaders_by_task[spec.binary]["test"], args.output, device)
        evaluation.append(row)
        print(f"{spec.name:24} test accuracy={row['accuracy']:.4f} macro-F1={row['macro_f1']:.4f}", flush=True)
    write_csv(args.output / "test_metrics.csv", evaluation)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
