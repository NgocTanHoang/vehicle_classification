"""Rebuild benchmark charts from the archived metrics, without GPU or checkpoints."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
NAMES = ["HOG + LinearSVC", "Custom CNN v5", "MobileNetV2 v6", "EfficientNet-B0 v3", "ViT-B/16 v2"]
COLORS = ["#697890", "#bf511e", "#2366af", "#008075", "#7742ab"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "text.color": "#152942", "axes.edgecolor": "#bcc7d2"})


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=175, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def heat(ax, values, labels, title, classes, limit):
    ax.imshow(values, cmap="Blues", vmin=0, vmax=limit, aspect="auto")
    ax.set_xticks(range(7), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title, pad=16)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.3f}" if limit == 1 else str(value), ha="center", va="center",
                color="white" if value > .58 * limit else "#16324c")


def main():
    table = ROOT / "model_comparison.csv"
    with table.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["model_key"] for r in rows] == ["hog_svm", "custom_cnn", "mobilenetv2", "efficientnet_b0", "vit"]
    classes = ["ambulance", "bicycle", "bus", "car", "fire_truck", "motorcycle", "truck"]
    matrices, scores = [], []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for i, row in enumerate(rows):
        folder = ROOT / "results" / row["model_key"]
        data = json.loads((folder / "metrics.json").read_text())
        test = data["test_metrics"]
        cm = np.array(test["confusion_matrix"])
        matrices.append(cm)
        assert list(test["per_class"]) == classes
        assert cm.sum(axis=1).tolist() == [270, 270, 270, 270, 136, 270, 270]
        assert round(cm.trace() / cm.sum(), 4) == test["accuracy"]
        f1 = 2 * cm.diagonal() / (cm.sum(axis=0) + cm.sum(axis=1))
        assert round(f1.mean(), 4) == test["macro_f1"]
        scores.append(f1)
        row.update(best_epoch=data["best_epoch"] or "", val_macro_f1=data["best_val_macro_f1"],
                   test_accuracy=test["accuracy"], test_macro_f1=test["macro_f1"])
        for key in ("fire_truck", "truck"):
            for metric in ("f1", "recall"):
                row[key + "_" + metric] = test["per_class"][key][metric]
        if not i:
            continue
        history = json.loads((folder / "history.json").read_text())
        best = max(history, key=lambda h: h["val_macro_f1"])
        assert best["epoch"] == data["best_epoch"] and best["val_macro_f1"] == data["best_val_macro_f1"]
        for ax, metric in zip(axes.flat, ["val_accuracy", "val_macro_f1", "train_loss", "val_loss"]):
            ax.plot([h["epoch"] for h in history], [h[metric] for h in history],
                    color=COLORS[i], label=NAMES[i], marker=".", lw=2)
            ax.scatter(best["epoch"], best[metric], s=75, facecolor="white", edgecolor=COLORS[i], lw=2, zorder=4)
            ax.set_title(metric.replace("val_", "Validation ").replace("train_", "Training ").replace("macro_f1", "Macro F1"))
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.2)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Training history    /    Rings mark the best validation Macro F1 epoch", fontsize=16)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 0), ncol=4)
    save(fig, "training_curves")
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(10, 4))
    for y, i in enumerate(sorted(range(5), key=lambda i: rows[i]["test_accuracy"])):
        acc = rows[i]["test_accuracy"]
        ax.barh(NAMES[i], acc, color=COLORS[i], height=.58)
        ax.text(acc-.012, y, f"{acc:.2%}", ha="right", va="center", color="white", weight="bold")
        ax.text(1.01, y, f"{matrices[i].trace():,} correct", va="center")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Test accuracy   /   1,756 images across seven classes", loc="left", pad=16)
    save(fig, "test_accuracy")
    fig, ax = plt.subplots(figsize=(10, 4))
    heat(ax, np.array(scores), NAMES, "Test F1 by class", classes, 1)
    save(fig, "class_f1")
    for ids, name in [([1, 4], "kaggle_confusion"), ([3], "confusion_matrix")]:
        fig, axes = plt.subplots(1, len(ids), figsize=(7 * len(ids), 5.5), layout="constrained")
        for ax, i in zip(np.atleast_1d(axes), ids):
            heat(ax, matrices[i], classes, NAMES[i], classes, 270)
            ax.set(xlabel="Predicted class", ylabel="True class")
        save(fig, name)


if __name__ == "__main__":
    main()
