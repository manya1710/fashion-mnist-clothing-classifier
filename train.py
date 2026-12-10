"""Train the baseline, full CNN and three single-change ablations on a CPU."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from fashion_data import CLASSES, load_portion, split_training


@dataclass(frozen=True)
class Experiment:
    name: str
    cnn: bool = True
    batch_norm: bool = True
    dropout: bool = True
    flip: bool = True


EXPERIMENTS = (
    Experiment("mlp", cnn=False, batch_norm=False, dropout=False, flip=False),
    Experiment("cnn"),
    Experiment("no_batch_norm", batch_norm=False),
    Experiment("no_dropout", dropout=False),
    Experiment("no_flip", flip=False),
)
SEEDS = (42, 73, 101)
BATCH = 256


def make_model(experiment):
    if not experiment.cnn:
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 72), nn.ReLU(),
                             nn.Linear(72, 10))
    layers = []
    for channels_in, channels_out in ((1, 12), (12, 24)):
        layers.append(nn.Conv2d(channels_in, channels_out, 3, padding=1))
        if experiment.batch_norm:
            layers.append(nn.BatchNorm2d(channels_out))
        layers.extend((nn.ReLU(), nn.MaxPool2d(2)))
    layers.extend((nn.Flatten(), nn.Linear(24 * 7 * 7, 48), nn.ReLU()))
    if experiment.dropout:
        layers.append(nn.Dropout(0.30))
    layers.append(nn.Linear(48, 10))
    return nn.Sequential(*layers)


def as_tensors(images, labels):
    pixels = torch.from_numpy(images).unsqueeze(1).to(torch.float32).div_(255)
    return pixels, torch.from_numpy(labels)


@torch.inference_mode()
def evaluate(model, dataset):
    model.eval()
    images, truth = dataset
    scores = torch.cat([model(group) for group in images.split(BATCH)])
    confidence, prediction = scores.softmax(dim=1).max(dim=1)
    accuracy = prediction.eq(truth).float().mean().item()
    return accuracy, prediction.numpy(), confidence.numpy()


def measure(truth, prediction):
    size = len(CLASSES)
    matrix = np.bincount(size * truth + prediction, minlength=size * size)
    matrix = matrix.reshape(size, size)
    correct = matrix.diagonal()
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    f1 = np.divide(2 * correct, actual + predicted,
                   out=np.zeros(size), where=(actual + predicted) > 0)
    return matrix, f1.mean().item()


def run_experiment(experiment, seed, training, validation, test, epochs):
    torch.manual_seed(seed)
    shuffle_rng = torch.Generator().manual_seed(seed + 1000)
    flip_rng = torch.Generator().manual_seed(seed + 2000)
    model = make_model(experiment)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    images, labels = training
    history = []
    best_val = -1.0
    start = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(labels), generator=shuffle_rng)
        loss_total = 0.0
        for batch_indices in order.split(BATCH):
            batch = images[batch_indices]
            if experiment.flip:
                flip = torch.rand(len(batch), generator=flip_rng) < 0.5
                batch[flip] = batch[flip].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), labels[batch_indices])
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(batch)

        val_accuracy, _, _ = evaluate(model, validation)
        history.append({"model": experiment.name, "seed": seed, "epoch": epoch,
                        "train_loss": loss_total / len(labels), "val_acc": val_accuracy})
        if val_accuracy > best_val:
            best_val = val_accuracy
            best_epoch = epoch
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
        print(f"{experiment.name:14} seed {seed:3} epoch {epoch}: "
              f"loss {history[-1]['train_loss']:.4f}, val {val_accuracy:.2%}", flush=True)

    elapsed = perf_counter() - start
    model.load_state_dict(best_weights)
    accuracy, prediction, confidence = evaluate(model, test)
    matrix, macro_f1 = measure(test[1].numpy(), prediction)
    summary = {
        "model": experiment.name, "seed": seed, "best_epoch": best_epoch,
        "val_acc": best_val, "test_acc": accuracy, "macro_f1": macro_f1,
        "params": sum(p.numel() for p in model.parameters()), "train_seconds": elapsed,
    }
    return summary, history, matrix, prediction, confidence, best_weights


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--models", choices=[e.name for e in EXPERIMENTS], nargs="+",
                        default=[e.name for e in EXPERIMENTS])
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive.")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    train_images, train_labels = load_portion(args.data, "train")
    test_images, test_labels = load_portion(args.data, "t10k")
    train_ids, val_ids = split_training(train_labels)
    training = as_tensors(train_images[train_ids], train_labels[train_ids])
    validation = as_tensors(train_images[val_ids], train_labels[val_ids])
    test = as_tensors(test_images, test_labels)
    np.savez_compressed(args.out / "split_indices.npz", train=train_ids, validation=val_ids)
    metadata = {
        "training_images": len(train_ids), "validation_images": len(val_ids),
        "test_images": len(test_labels), "split_seed": 31415, "classes": CLASSES,
        "epochs": args.epochs, "batch_size": BATCH, "seeds": args.seeds,
        "threads": args.threads, "torch": str(torch.__version__), "numpy": np.__version__,
        "selection": "highest validation accuracy, earliest epoch on ties",
    }
    (args.out / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                              encoding="utf-8")

    summaries, curves = [], []
    for experiment in EXPERIMENTS:
        if experiment.name not in args.models:
            continue
        for seed in args.seeds:
            summary, history, matrix, pred, conf, weights = run_experiment(
                experiment, seed, training, validation, test, args.epochs)
            summaries.append(summary)
            curves.extend(history)
            filename = f"confusion_{experiment.name}_{seed}.csv"
            np.savetxt(args.out / filename, matrix, fmt="%d", delimiter=",",
                       header=",".join(CLASSES), comments="")
            if experiment.name == "cnn" and seed == 42:
                torch.save(weights, args.out / "cnn_seed42.pt")
                np.savez_compressed(args.out / "cnn_seed42_predictions.npz",
                                    truth=test_labels, prediction=pred, confidence=conf)
            save_csv(args.out / "runs.csv", summaries)
            save_csv(args.out / "learning_curves.csv", curves)
            print(f"{experiment.name} seed {seed}: test {summary['test_acc']:.2%}", flush=True)


if __name__ == "__main__":
    main()
