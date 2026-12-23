"""Patient-wise cross-validation of the transformer and two baselines.

    python -m lungsound.evaluate --data path/to/ICBHI_final_database

Every setting is fixed in advance. There is no early stopping or tuning on the test folds,
and augmented copies are made only for training patients.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .data import load_recordings, patient_folds
from .features import Embedder
from .model import AudioTransformerClassifier, collate

matplotlib.use("Agg")
AUGMENTED_COPIES = 3  # per training recording, for every class except the largest


def training_items(train_idx, y):
    """(recording index, variant) pairs: originals, plus augmented copies of the smaller classes."""
    largest = Counter(y[train_idx]).most_common(1)[0][0]
    items = [(i, 0) for i in train_idx]
    return items + [(i, v) for i in train_idx if y[i] != largest for v in range(1, AUGMENTED_COPIES + 1)]


def train_transformer(sequences, targets, n_classes, device, epochs, seed, batch_size=16, lr=1e-4):
    torch.manual_seed(seed)
    model = AudioTransformerClassifier(n_classes).to(device)
    targets = torch.as_tensor(targets)
    counts = torch.bincount(targets, minlength=n_classes).float()
    loss_fn = nn.CrossEntropyLoss(weight=(len(targets) / (n_classes * counts)).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(targets)).split(batch_size):
            x, mask = collate([sequences[i] for i in batch])
            loss = loss_fn(model(x.to(device), mask.to(device)), targets[batch].to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    return model


@torch.no_grad()
def predict(model, sequences, device, batch_size=32):
    model.eval()
    out = []
    for i in range(0, len(sequences), batch_size):
        x, mask = collate(sequences[i:i + batch_size])
        out.append(model(x.to(device), mask.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def summarise(y, pred, folds, classes):
    per_fold = [f1_score(y[te], pred[te], labels=range(len(classes)), average="macro", zero_division=0)
                for _, te in folds]
    report = classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0)
    return {
        "accuracy": round(accuracy_score(y, pred), 3),
        "balanced_accuracy": round(balanced_accuracy_score(y, pred), 3),
        "macro_f1": round(f1_score(y, pred, average="macro"), 3),
        "macro_f1_per_fold": [round(f, 3) for f in per_fold],
        "per_class": {c: {k: round(report[c][k], 3) for k in ("precision", "recall", "f1-score", "support")}
                      for c in classes},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path, help="folder with the .wav files and labels.txt")
    parser.add_argument("--cache", default=Path("cache"), type=Path)
    parser.add_argument("--out", default=Path("results"), type=Path)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    recordings = load_recordings(args.data)
    classes = sorted({r.label for r in recordings})
    y = np.array([classes.index(r.label) for r in recordings])
    folds = patient_folds(recordings, seed=args.seed)
    embed = Embedder(args.cache, device)

    needed = sorted({item for tr, te in folds for item in training_items(tr, y) + [(i, 0) for i in te]})
    seqs = {}
    for n, (i, variant) in enumerate(needed, 1):
        seqs[i, variant] = embed(recordings[i].path, variant)
        if n % 100 == 0 or n == len(needed):
            print(f"embeddings {n}/{len(needed)}", flush=True)
    embed.model = None

    preds = {name: np.empty(len(y), dtype=int) for name in ("majority_class", "logistic_regression", "transformer")}
    for k, (tr, te) in enumerate(folds, 1):
        items = training_items(tr, y)
        train_seqs, train_y = [seqs[item] for item in items], np.array([y[i] for i, _ in items])
        test_seqs = [seqs[i, 0] for i in te]
        preds["majority_class"][te] = Counter(y[tr]).most_common(1)[0][0]
        baseline = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000))
        baseline.fit([s.mean(0) for s in train_seqs], train_y)
        preds["logistic_regression"][te] = baseline.predict([s.mean(0) for s in test_seqs])
        model = train_transformer(train_seqs, train_y, len(classes), device, args.epochs, args.seed)
        preds["transformer"][te] = predict(model, test_seqs, device)
        print(f"fold {k}/{len(folds)} done", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "protocol": {"folds": len(folds), "split": "by patient", "epochs": args.epochs, "seed": args.seed,
                     "recordings": len(y), "patients": len({r.patient for r in recordings})},
        "models": {name: summarise(y, p, folds, classes) for name, p in preds.items()},
    }
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    display = ConfusionMatrixDisplay.from_predictions(
        y, preds["transformer"], display_labels=classes, normalize="true", values_format=".2f",
        cmap="Blues", xticks_rotation=45)
    display.ax_.set_title("Transformer: share of each true class (unseen patients)")
    display.figure_.set_size_inches(8, 7)
    display.figure_.tight_layout()
    display.figure_.savefig(args.out / "confusion_matrix.png", dpi=130)
    for name, r in results["models"].items():
        print(f"{name:20} accuracy {r['accuracy']:.3f}  balanced {r['balanced_accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
