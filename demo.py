"""Show the trained CNN's predictions for the examples included with the project."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from fashion_data import CLASSES
from train import EXPERIMENTS, as_tensors, make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--image", type=Path, help="Optional PNG contact sheet to write")
    args = parser.parse_args()

    torch.set_num_threads(2)
    model = make_model(EXPERIMENTS[1])
    checkpoint = args.results / "cnn_seed42.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    with np.load(args.results / "demo_samples.npz") as sample:
        images, truth, indices = sample["images"], sample["truth"], sample["indices"]
    inputs, _ = as_tensors(images, truth)
    with torch.inference_mode():
        probabilities = model(inputs).softmax(dim=1)
        confidence, predictions = probabilities.max(dim=1)

    print("Index   Actual         Predicted       Score")
    for index, label, prediction, score in zip(indices, truth, predictions, confidence):
        print(f"{index:5}   {CLASSES[label]:13}  {CLASSES[prediction]:13}   {score:6.1%}")

    if args.image:
        tile_width, tile_height = 164, 180
        sheet = Image.new("RGB", (len(images) * tile_width, tile_height), "#f6f6f4")
        labels = ImageDraw.Draw(sheet)
        for column, (pixels, label, predicted) in enumerate(zip(images, truth, predictions)):
            x = column * tile_width + 12
            thumbnail = Image.fromarray(pixels).resize((112, 112), Image.Resampling.NEAREST)
            sheet.paste(thumbnail, (x, 8))
            labels.text((x, 128), f"Actual / {CLASSES[label]}", fill="black")
            labels.text((x, 148), f"Guess / {CLASSES[predicted]}", fill="black")
        sheet.save(args.image)
        print(f"\nWrote {args.image}")


if __name__ == "__main__":
    main()
