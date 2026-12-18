"""Предсказание класса для изображения из чекпойнта лабораторной."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from data_pipeline import CLASS_LABELS
from train import Experiment, make_model, preprocess


@torch.inference_mode()
def predict(checkpoint_path, image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    spec = Experiment(**checkpoint["spec"])
    model = make_model(spec, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with Image.open(image_path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        image = np.array(rgb.resize((256, 256), Image.Resampling.BILINEAR))
    batch = torch.from_numpy(image).unsqueeze(0)
    logits = model(preprocess(batch, device, spec.binary, augment=False))
    if spec.binary:
        positive = logits.sigmoid().item()
        scores = [1 - positive, positive]
    else:
        scores = logits.softmax(dim=1).squeeze(0).tolist()
    label = int(scores[1] >= 0.5) if spec.binary else int(np.argmax(scores))
    return {
        "label": label,
        "class_name": CLASS_LABELS[label],
        "scores": {CLASS_LABELS[index]: value for index, value in enumerate(scores)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(json.dumps(predict(args.checkpoint, args.image), ensure_ascii=True, indent=2))
