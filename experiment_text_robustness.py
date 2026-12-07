"""Evaluate text-to-image robustness under meaning-preserving rewrites."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

from test import Test


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "experiment_results" / "text_robustness"

# Every list follows exactly the same order as demo_data/cases.json.
REWRITES = {
    "short": [
        "a woman displaying artwork at home",
        "colorful ice cream dessert",
        "an old portrait of Mary Todd Lincoln",
        "a modern maternity clothing shop",
        "birds flying over a flooded field",
        "two businessmen posing in an office",
        "a vintage automobile at an auction",
        "a panda relaxing",
        "a Michelangelo drawing of archers",
        "an art conservator working in a museum",
    ],
    "synonym": [
        "a female celebrity standing beside her art collection",
        "several scoops of Caribbean-style frozen dessert",
        "a historic photograph of Mary Todd Lincoln",
        "a contemporary store selling maternity fashion",
        "a flock of migratory birds above a wet field",
        "two company founders posing for a business portrait",
        "a classic 1948 car prepared for sale",
        "a giant panda resting peacefully",
        "a Renaissance artwork created by Michelangelo",
        "a museum specialist preserving a painting",
    ],
    "sentence": [
        "artworks are displayed inside a woman's home",
        "different flavors of ice cream are served together",
        "Mary Todd Lincoln appears in a nineteenth-century portrait",
        "pregnancy clothing is displayed inside a modern shop",
        "migratory birds are passing over a field covered with water",
        "two founders are photographed at their company headquarters",
        "an antique car is being presented before an auction",
        "a panda is taking a rest at a breeding center",
        "archers are shown in a drawing attributed to Michelangelo",
        "a conservator is examining and preserving artwork in a museum",
    ],
}


class Reporter:
    def __init__(self):
        self.lines = []

    def write(self, text=""):
        text = str(text)
        print(text)
        self.lines.append(text)

    def save(self, path):
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def evaluate_queries(lab, group_name, queries):
    """Evaluate ten rewritten queries against the ten candidate images."""
    if len(queries) != len(lab.gallery):
        raise ValueError(f"{group_name} contains {len(queries)} queries; expected {len(lab.gallery)}")

    text_features = lab.model.encode_text(queries)
    similarities = lab.model.similarity(lab.images, text_features)
    details = []
    ranks = []

    for query_index, query in enumerate(queries):
        scores = similarities[:, query_index]
        order = np.argsort(-scores)
        target_index = query_index
        target_rank = int(np.where(order == target_index)[0][0]) + 1
        top1_index = int(order[0])
        top2_index = int(order[1])
        ranks.append(target_rank)

        details.append(
            {
                "text_group": group_name,
                "query_index": query_index,
                "query": query,
                "target_rank": target_rank,
                "target_score": float(scores[target_index]),
                "top1_index": top1_index,
                "top1_score": float(scores[top1_index]),
                "top2_score": float(scores[top2_index]),
                "top1_top2_margin": float(scores[top1_index] - scores[top2_index]),
                "is_top1_correct": top1_index == target_index,
                "target_article_id": lab.gallery[target_index]["article_id"],
                "predicted_article_id": lab.gallery[top1_index]["article_id"],
                "predicted_headline": lab.gallery[top1_index]["headline"],
            }
        )

    ranks_array = np.asarray(ranks, dtype=np.int64)
    metrics = {
        "text_group": group_name,
        "recall_at_1": float(np.mean(ranks_array <= 1)),
        "recall_at_3": float(np.mean(ranks_array <= 3)),
        "recall_at_5": float(np.mean(ranks_array <= 5)),
        "mean_rank": float(np.mean(ranks_array)),
        "median_rank": float(np.median(ranks_array)),
        "mean_target_score": float(np.mean([row["target_score"] for row in details])),
        "mean_top1_top2_margin": float(np.mean([row["top1_top2_margin"] for row in details])),
    }
    return details, metrics


def save_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary_rows, output_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return False

    labels = [row["text_group"].capitalize() for row in summary_rows]
    x = np.arange(len(labels))

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    recalls = [row["recall_at_1"] * 100 for row in summary_rows]
    bars = axes[0].bar(x, recalls, color=["#4c78a8", "#72b7b2", "#f2cf5b", "#e45756"])
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Recall@1 (%)")
    axes[0].set_title("Top-1 Retrieval Accuracy")
    axes[0].bar_label(bars, fmt="%.0f%%", padding=3)

    mean_ranks = [row["mean_rank"] for row in summary_rows]
    bars = axes[1].bar(x, mean_ranks, color=["#4c78a8", "#72b7b2", "#f2cf5b", "#e45756"])
    axes[1].set_ylim(0, max(2.0, max(mean_ranks) * 1.25))
    axes[1].set_ylabel("Mean rank (lower is better)")
    axes[1].set_title("Correct-Image Rank")
    axes[1].bar_label(bars, fmt="%.2f", padding=3)

    target_scores = [row["mean_target_score"] for row in summary_rows]
    bars = axes[2].bar(x, target_scores, color=["#4c78a8", "#72b7b2", "#f2cf5b", "#e45756"])
    lower = min(target_scores)
    upper = max(target_scores)
    padding = max(0.03, (upper - lower) * 0.35)
    axes[2].set_ylim(max(0, lower - padding), min(1, upper + padding))
    axes[2].set_ylabel("Mean cosine similarity")
    axes[2].set_title("Target-Pair Similarity")
    axes[2].bar_label(bars, fmt="%.3f", padding=3)

    for axis in axes:
        axis.set_xticks(x, labels, rotation=20, ha="right")
        axis.grid(axis="y", linestyle="--", alpha=0.3)

    figure.suptitle("Text Rewrite Robustness", fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return True


def plot_rank_heatmap(detail_rows, output_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return False

    group_names = ["original"] + list(REWRITES.keys())
    rank_matrix = np.asarray(
        [
            [row["target_rank"] for row in detail_rows if row["text_group"] == group]
            for group in group_names
        ],
        dtype=np.int64,
    )

    figure, axis = plt.subplots(figsize=(10.0, 4.2))
    image = axis.imshow(rank_matrix, cmap="RdYlGn_r", vmin=1, vmax=10, aspect="auto")
    figure.colorbar(image, ax=axis, label="Correct-image rank")
    axis.set_xticks(range(10), [str(i + 1) for i in range(10)])
    axis.set_yticks(range(len(group_names)), [name.capitalize() for name in group_names])
    axis.set_xlabel("Image-text pair index")
    axis.set_ylabel("Text version")
    axis.set_title("Correct-Image Rank for Each Rewritten Query")

    for row in range(rank_matrix.shape[0]):
        for column in range(rank_matrix.shape[1]):
            axis.text(column, row, str(rank_matrix[row, column]), ha="center", va="center", fontsize=9)

    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return True


def main():
    parser = argparse.ArgumentParser(description="Text rewrite robustness experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for result files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--no-plot", action="store_true", help="Do not generate PNG figures")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter = Reporter()

    reporter.write("Loading the NumPy OpenCLIP model and ten candidate images...")
    lab = Test()
    query_groups = {"original": [row["text"] for row in lab.gallery], **REWRITES}

    all_details = []
    summary_rows = []

    reporter.write()
    reporter.write("=" * 78)
    reporter.write("Text Rewrite Robustness Experiment")
    reporter.write("=" * 78)

    for group_name, queries in query_groups.items():
        details, metrics = evaluate_queries(lab, group_name, queries)
        all_details.extend(details)
        summary_rows.append(metrics)

        reporter.write()
        reporter.write(f"[{group_name.upper()}]")
        reporter.write(f"Recall@1: {metrics['recall_at_1']:.2%}")
        reporter.write(f"Recall@3: {metrics['recall_at_3']:.2%}")
        reporter.write(f"Recall@5: {metrics['recall_at_5']:.2%}")
        reporter.write(f"Mean rank: {metrics['mean_rank']:.2f}")
        reporter.write(f"Median rank: {metrics['median_rank']:.2f}")
        reporter.write(f"Mean target score: {metrics['mean_target_score']:.4f}")
        reporter.write(f"Mean Top-1/Top-2 margin: {metrics['mean_top1_top2_margin']:.4f}")

        for row in details:
            reporter.write(
                f"  query {row['query_index'] + 1:02d}: rank={row['target_rank']:2d}, "
                f"target score={row['target_score']:.4f}, "
                f"top1={'CORRECT' if row['is_top1_correct'] else 'WRONG'} | {row['query']}"
            )

    original_r1 = summary_rows[0]["recall_at_1"]
    for row in summary_rows:
        row["recall_at_1_drop_from_original"] = original_r1 - row["recall_at_1"]

    save_csv(output_dir / "robustness_details.csv", all_details, list(all_details[0].keys()))
    save_csv(output_dir / "robustness_summary.csv", summary_rows, list(summary_rows[0].keys()))
    (output_dir / "robustness_summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.no_plot:
        summary_plotted = plot_summary(summary_rows, output_dir / "robustness_summary.png")
        ranks_plotted = plot_rank_heatmap(all_details, output_dir / "robustness_ranks.png")
        if not summary_plotted or not ranks_plotted:
            reporter.write()
            reporter.write("Plots skipped: Matplotlib is not installed.")
            reporter.write("Install it with: conda install matplotlib")

    reporter.write()
    reporter.write(f"Results saved to: {output_dir}")
    reporter.save(output_dir / "console_output.txt")


if __name__ == "__main__":
    main()
