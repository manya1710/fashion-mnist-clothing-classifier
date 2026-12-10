"""Summarize the raw runs and select concrete test examples for the demo."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image

from fashion_data import CLASSES, load_portion


def contact_sheet(images, path, tile=160, gap=18):
    """Enlarge actual 28×28 benchmark images without smoothing their pixels."""
    width = len(images) * tile + (len(images) - 1) * gap
    sheet = Image.new("RGB", (width, tile), "#ffffff")
    for column, pixels in enumerate(images):
        image = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST)
        sheet.paste(image, (column * (tile + gap), 0))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    results = args.results
    with (results / "runs.csv").open(newline="", encoding="utf-8") as file:
        runs = list(csv.DictReader(file))

    cnn_by_seed = {r["seed"]: float(r["test_acc"]) for r in runs if r["model"] == "cnn"}
    summary = {}
    for name in dict.fromkeys(run["model"] for run in runs):
        group = [run for run in runs if run["model"] == name]
        values = [100 * float(run["test_acc"]) for run in group]
        differences = [100 * (float(run["test_acc"]) - cnn_by_seed[run["seed"]])
                       for run in group if run["seed"] in cnn_by_seed]
        summary[name] = {
            "accuracy": mean(values), "sd": stdev(values) if len(values) > 1 else None,
            "macro_f1": mean(100 * float(run["macro_f1"]) for run in group),
            "val_acc": mean(100 * float(run["val_acc"]) for run in group),
            "time": mean(float(run["train_seconds"]) for run in group),
            "params": int(group[0]["params"]),
            "delta_vs_cnn": mean(differences) if differences else None,
            "paired_changes": differences, "seeds": [int(run["seed"]) for run in group],
        }

    test_images, truth = load_portion(args.data, "t10k")
    with np.load(results / "cnn_seed42_predictions.npz") as data:
        prediction, confidence = data["prediction"], data["confidence"]
        if not np.array_equal(truth, data["truth"]):
            raise ValueError("Saved predictions do not line up with the test labels.")
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (truth, prediction), 1)
    errors = confusion.copy()
    np.fill_diagonal(errors, 0)
    sorted_errors = sorted(np.ndindex(errors.shape),
                           key=lambda ij: errors[ij], reverse=True)
    demos, error_pairs = [], []
    for actual, predicted in sorted_errors[:3]:
        candidates = np.flatnonzero((truth == actual) & (prediction == predicted))
        index = candidates[confidence[candidates].argmax()]
        demos.append(index)
        error_pairs.append({"actual": CLASSES[actual], "predicted": CLASSES[predicted],
                            "count": int(errors[actual, predicted])})

    # Include correctly recognized footwear and trousers in the live demo.
    for label in (1, 9):
        demos.append(np.flatnonzero((truth == label) & (prediction == label))[0])
    demo = [{"index": int(i), "actual": CLASSES[truth[i]],
             "predicted": CLASSES[prediction[i]], "score": float(confidence[i])}
            for i in demos]
    np.savez_compressed(results / "demo_samples.npz", images=test_images[demos],
                        truth=truth[demos], indices=demos)
    contact_sheet(test_images[demos[:3]], results / "failure_examples.png")
    class_ids = [0, 1, 6, 7, 8, 9]
    representative = [np.flatnonzero(truth == label)[0] for label in class_ids]
    contact_sheet(test_images[representative], results / "dataset_examples.png")
    analysis = {
        "models": summary, "common_errors_seed42": error_pairs,
        "recall_seed42": dict(zip(CLASSES, (100 * confusion.diagonal() / confusion.sum(1)))),
        "error_count_seed42": int(np.count_nonzero(truth != prediction)),
        "demo": demo, "dataset_example_labels": [CLASSES[label] for label in class_ids],
    }
    (results / "summary.json").write_text(json.dumps(analysis, indent=2) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
