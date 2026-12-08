import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

COLORS = {"L_R": "white", "L_all": "#93c47d"}
EDGE_COLORS = {"L_R": "black", "L_all": "#38761d"}
EDGE_LINEWIDTH = 1.6
BOX_WIDTH = 0.32
OFFSETS = {"L_R": -0.2, "L_all": 0.2}


# loads the per-run precondition-match percentages for L_R and L_all from an rq1 MNIST results file
def load_match(results_path):
    with open(results_path) as f:
        data = json.load(f)
    return data["gen"], data["gen_fulldata"]


# boxplot of L_R vs L_all precondition match per requirement, colors described in the caption instead of a legend
def plot_ablation(gen, gen_fulldata, out_path, labels=None):
    n_req = len(gen)
    labels = labels or [f"M{i+1}" for i in range(n_req)]
    l_r = dict(zip(labels, gen))
    l_all = dict(zip(labels, gen_fulldata))

    fig, ax = plt.subplots(figsize=(10, 6))
    index = np.arange(n_req, dtype=float)

    for tech, data in (("L_R", l_r), ("L_all", l_all)):
        boxes = [data[label] for label in labels]
        positions = index + OFFSETS[tech]
        bp = ax.boxplot(boxes, positions=positions, widths=BOX_WIDTH, patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor(COLORS[tech])
            box.set_edgecolor(EDGE_COLORS[tech])
            box.set_linewidth(EDGE_LINEWIDTH)
        for part in ("whiskers", "caps", "medians"):
            for line in bp[part]:
                line.set_color(EDGE_COLORS[tech] if part != "medians" else "black")
                line.set_linewidth(EDGE_LINEWIDTH if part == "medians" else 1.2)

    for i in range(n_req - 1):
        ax.axvline((index[i] + index[i + 1]) / 2, color="black", linestyle="--", linewidth=0.8)

    fontsize = 15
    ax.set_xticks(index)
    ax.set_xticklabels(labels)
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

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


def main(args):
    gen, gen_fulldata = load_match(args.results_json)
    plot_ablation(gen, gen_fulldata, args.out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation: L_R vs L_all precondition match on MNIST")
    parser.add_argument("--results_json", default=os.path.join("results", "rq1_mnist.json"), type=str)
    parser.add_argument("--out_path", default=os.path.join("results", "rq1", "mnist_lora_r_vs_all.png"), type=str)
    args = parser.parse_args()
    main(args)
