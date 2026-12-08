import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

DATASETS = ["sgsm", "imagenet", "celeba", "mnist"]
DATASET_LABELS = {"sgsm": "SGSM", "imagenet": "ImageNet", "celeba": "CelebA-HQ", "mnist": "MNIST"}
REQ_PREFIX = {"sgsm": "S", "imagenet": "I", "celeba": "C", "mnist": "M"}

COLORS = {"gen": "white", "gen_human": "lightgray", "flux": "lightblue"}
EDGE_COLOR = "black"
BOX_WIDTH = 0.18


# loads one dataset's rq1 results file (test/gen/gen_human/flux, whichever are present); returns None if missing
def load_dataset(results_dir, name):
    path = os.path.join(results_dir, f"rq1_{name}.json")
    if not os.path.exists(path):
        print(f"no results found at {path}, skipping {name}")
        return None
    with open(path) as f:
        return json.load(f)


# draws one dataset's held-out test accuracy (black bar) and L_R / L_R^H / Flux box plots (gray/white/blue)
def plot_dataset(ax, data, positions):
    series = [key for key in ("gen", "gen_human", "flux") if key in data]
    n_box = len(series)
    box_start = -(n_box - 1) / 2
    if "test" in data:
        ax.bar(positions + box_start * BOX_WIDTH - BOX_WIDTH, data["test"], BOX_WIDTH, color="black")
    for i, key in enumerate(series):
        bp = ax.boxplot(data[key], positions=positions + (box_start + i) * BOX_WIDTH,
                         widths=BOX_WIDTH * 0.85, patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor(COLORS[key])
            box.set_edgecolor(EDGE_COLOR)


# builds the paper's Figure 3 (precondition match per requirement, across all four datasets) and saves it
def main(args):
    fig, ax = plt.subplots(figsize=(16, 6))
    cursor = 0
    xticks, xticklabels, boundaries = [], [], []
    for name in DATASETS:
        data = load_dataset(args.results_dir, name)
        if data is None:
            continue
        n_req = len(data["gen"])
        positions = cursor + np.arange(n_req, dtype=float)
        plot_dataset(ax, data, positions)
        xticks.extend(positions)
        xticklabels.extend(f"{REQ_PREFIX[name]}{i + 1}" for i in range(n_req))
        mid = cursor + (n_req - 1) / 2
        ax.text(mid, -15, DATASET_LABELS[name], ha="center", va="center", fontsize=15, fontweight="bold")
        cursor += n_req
        boundaries.append(cursor - 0.5)

    for b in boundaries[:-1]:
        ax.axvline(b, color="black", linestyle="--")

    fontsize = 15
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.set_yticks(np.arange(0, 101, step=10))
    ax.set_yticklabels(np.arange(0, 101, step=10))
    ax.tick_params(axis="both", which="major", labelsize=fontsize)
    ax.set_xlabel("Requirements", fontweight="bold", fontsize=fontsize)
    ax.set_ylabel("Precondition Match (%)", fontweight="bold", fontsize=fontsize)
    for tick in ax.get_xticklabels():
        tick.set_fontsize(12)
        tick.set_fontweight("bold")
    for tick in ax.get_yticklabels():
        tick.set_fontsize(12)
        tick.set_fontweight("bold")

    plt.subplots_adjust(bottom=0.2)
    plt.tight_layout()
    plt.savefig(args.out_path)
    print(f"wrote {args.out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draws Figure 3: precondition match per requirement, all datasets")
    parser.add_argument("--results_dir", default="results", type=str)
    parser.add_argument("--out_path", default=os.path.join("Figures", "rq1.png"), type=str)
    args = parser.parse_args()
    main(args)
