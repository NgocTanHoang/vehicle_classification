"""Render the dataset and shortcut diagnostics from archived audit tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "audit"
FIG = ROOT / "figures"
FINAL = "Direct Resize 256x256, JPEG Q=70"
BLUE, TEAL, AMBER = "#24528a", "#00776c", "#c05420"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bec9d5", "text.color": "#122c48", "axes.titleweight": "bold"})


def render(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def counts():
    metadata = ROOT.parent / "data/metadata"
    rows = read_csv(metadata / "dataset_summary.csv")
    labels = [r["class_name"] for r in rows]
    stages = np.array([[int(r[k]) for r in rows]
                       for k in ("combined_orig", "after_dedup", "final_balanced")])
    assert stages.sum(axis=1).tolist() == [14030, 13665, 11705]
    splits = {r["class_name"]: r for r in read_csv(metadata / "split_report.csv")}
    parts = np.array([[int(splits[c][k]) for c in labels] for k in ("train", "val", "test")])
    assert np.array_equal(parts.sum(axis=0), stages[-1])
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.3))
    left = np.zeros(len(labels))
    for name, values, color in zip(["Train", "Validation", "Test"], parts, [BLUE, TEAL, AMBER]):
        bars = ax.barh(y, values, left=left, color=color, height=.72, label=f"{name} ({values.sum():,})")
        ax.bar_label(bars, label_type="center", color="white", fontsize=9)
        left += values
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("Final split   /   " + FINAL, loc="left", pad=14)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.1), frameon=False)
    render(fig, "class_distribution")

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (name, values, color) in enumerate(zip(["Raw + external", "Cleaned", "Final"], stages,
                                                  [BLUE, AMBER, TEAL])):
        bars = ax.bar(y + (i - 1) * .26, values, .25, color=color, label=f"{name} ({values.sum():,})")
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_xticks(y, labels)
    ax.set_ylim(0, 3800)
    ax.set_ylabel("Images")
    ax.set_title("From original images to the final dataset", loc="left", pad=16)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.09), frameon=False)
    render(fig, "dataset_cleaning_summary")

    sources = read_csv(AUDIT / "source_class_distribution.csv")
    keys = list(sources[0])[1:-1]
    lookup = {r["label"]: r for r in sources}
    matrix = np.array([[int(lookup[c][k]) for k in keys] for c in labels])
    assert np.array_equal(matrix.sum(axis=1), stages[0])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    im = ax.imshow(matrix / stages[0, :, None], aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(y, labels)
    ax.set_xticks(range(5), ["Original", "Fire truck\ncollection", "Kaggle\nambulance", "Kaggle\nbicycle", "Open Images\nV7"])
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, f"{n:,}", ha="center", va="center", color="white" if n > stages[0, i]*.55 else BLUE)
    fig.colorbar(im, ax=ax, format=PercentFormatter(1), label="Share within class")
    ax.set_title("Image counts by source before deduplication", loc="left", pad=15)
    render(fig, "data_source_heatmap")


def shortcut():
    def read(name):
        return json.loads((AUDIT / (name + ".json")).read_text())

    old = read("shortcut_audit_summary")
    letter = read("shortcut_after_fix")
    direct = read("shortcut_after_direct_resize")
    meta = [[d["logreg_acc_mean"], d["rf_acc_mean"]] for d in
            (old["raw_and_external_shortcut"], old["processed_before_fix_shortcut"], letter)]
    meta.append([direct["metadata_logreg_acc"], direct["metadata_rf_acc"]])
    # Historical Letterbox border scores from the README experiment table.
    border = [[.2230, .2190], [direct["border_logreg_acc"], direct["border_rf_acc"]]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, width_ratios=[2, 1])
    for ax, data, title, labels in zip(axes, (meta, border), ("Metadata only", "Borders only"),
                                      (["Raw + external", "Before fix", "Letterbox", "Direct resize"],
                                       ["Letterbox", "Direct resize"])):
        for i, (model, color) in enumerate([("Logistic regression", BLUE), ("Random forest", TEAL)]):
            bars = ax.bar(np.arange(len(data)) + (i - .5)*.38, np.array(data)[:, i]*100,
                          .36, label=model, color=color)
            ax.bar_label(bars, fmt="%.2f%%", fontsize=9, padding=3)
        ax.axhline(100/7, color=AMBER, ls="--", lw=1.6, label="Uniform random (14.29%)")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, 53)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_title(title, pad=12)
    axes[0].set_ylabel("Mean accuracy across five folds")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, .01))
    render(fig, "shortcut_cv_comparison")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    counts()
    shortcut()
