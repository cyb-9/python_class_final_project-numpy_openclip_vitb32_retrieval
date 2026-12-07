"""Evaluate complete 10 x 10 bidirectional image-text retrieval.

The script prints the results and also saves machine-readable tables, a text
summary, and (when Matplotlib is installed) a similarity heatmap.
"""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

from test import Test


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "experiment_results" / "full_retrieval"


class Reporter:
    """Print each line and retain the same content for a result text file."""

    def __init__(self):
        self.lines = []

    def write(self, text=""):
        text = str(text)
        print(text)
        self.lines.append(text)

    def save(self, path):
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def calculate_metrics(ranks):
    ranks = np.asarray(ranks, dtype=np.int64)
    return {
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_3": float(np.mean(ranks <= 3)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
    }


def evaluate_direction(similarities, gallery, direction):
    """Return per-query records and ranks for one retrieval direction."""
    records = []
    ranks = []

    for query_index in range(len(gallery)):
        if direction == "text_to_image":
            scores = similarities[:, query_index]
        else:
            scores = similarities[query_index, :]

        order = np.argsort(-scores)
        target_index = query_index
        target_position = int(np.where(order == target_index)[0][0])
        target_rank = target_position + 1
        top1_index = int(order[0])
        top2_index = int(order[1])
        ranks.append(target_rank)

        records.append(
            {
                "direction": direction,
                "query_index": query_index,
                "target_index": target_index,
                "target_rank": target_rank,
                "target_score": float(scores[target_index]),
                "top1_index": top1_index,
                "top1_score": float(scores[top1_index]),
                "top2_score": float(scores[top2_index]),
                "top1_top2_margin": float(scores[top1_index] - scores[top2_index]),
                "is_top1_correct": top1_index == target_index,
                "predicted_article_id": gallery[top1_index]["article_id"],
                "predicted_headline": gallery[top1_index]["headline"],
                "target_article_id": gallery[target_index]["article_id"],
            }
        )

    return records, ranks


def save_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_similarity_matrix(path, similarities):
    labels = [f"text_{index + 1:02d}" for index in range(similarities.shape[1])]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image/text"] + labels)
        for index, row in enumerate(similarities):
            writer.writerow([f"image_{index + 1:02d}"] + [f"{value:.8f}" for value in row])


def plot_similarity_heatmap(similarities, output_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ModuleNotFoundError:
        return False

    count = similarities.shape[0]
    figure, axis = plt.subplots(figsize=(9.2, 7.6))
    image = axis.imshow(similarities, cmap="YlGnBu", aspect="equal")
    figure.colorbar(image, ax=axis, label="Cosine similarity")

    axis.set_xticks(range(count), [str(i + 1) for i in range(count)])
    axis.set_yticks(range(count), [str(i + 1) for i in range(count)])
    axis.set_xlabel("Text index")
    axis.set_ylabel("Image index")
    axis.set_title("10 x 10 Image-Text Similarity Matrix")

    threshold = float((similarities.min() + similarities.max()) / 2)
    for row in range(count):
        for column in range(count):
            value = float(similarities[row, column])
            color = "white" if value > threshold else "black"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)
        axis.add_patch(Rectangle((row - 0.5, row - 0.5), 1, 1, fill=False, edgecolor="#d62728", linewidth=1.6))

    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return True


def print_metrics(reporter, title, metrics):
    reporter.write()
    reporter.write(title)
    reporter.write("-" * len(title))
    reporter.write(f"Recall@1:   {metrics['recall_at_1']:.2%}")
    reporter.write(f"Recall@3:   {metrics['recall_at_3']:.2%}")
    reporter.write(f"Recall@5:   {metrics['recall_at_5']:.2%}")
    reporter.write(f"Mean rank:  {metrics['mean_rank']:.2f}")
    reporter.write(f"Median rank:{metrics['median_rank']:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Complete 10 x 10 bidirectional retrieval experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for result files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--no-plot", action="store_true", help="Do not generate the heatmap")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter = Reporter()

    reporter.write("Loading the NumPy OpenCLIP model and ten image-text pairs...")
    lab = Test()
    similarities = lab.model.similarity(lab.images, lab.texts)

    t2i_records, t2i_ranks = evaluate_direction(similarities, lab.gallery, "text_to_image")
    i2t_records, i2t_ranks = evaluate_direction(similarities, lab.gallery, "image_to_text")
    metrics = {
        "text_to_image": calculate_metrics(t2i_ranks),
        "image_to_text": calculate_metrics(i2t_ranks),
    }

    reporter.write()
    reporter.write("=" * 78)
    reporter.write("Complete 10 x 10 Bidirectional Retrieval")
    reporter.write("=" * 78)

    for record in t2i_records + i2t_records:
        short_direction = "T2I" if record["direction"] == "text_to_image" else "I2T"
        reporter.write(
            f"{short_direction} query {record['query_index'] + 1:02d}: "
            f"target rank={record['target_rank']:2d}, "
            f"target score={record['target_score']:.4f}, "
            f"margin={record['top1_top2_margin']:.4f}, "
            f"top1={'CORRECT' if record['is_top1_correct'] else 'WRONG'}"
        )

    print_metrics(reporter, "Text-to-Image metrics", metrics["text_to_image"])
    print_metrics(reporter, "Image-to-Text metrics", metrics["image_to_text"])

    detail_rows = t2i_records + i2t_records
    save_csv(output_dir / "retrieval_details.csv", detail_rows, list(detail_rows[0].keys()))
    save_similarity_matrix(output_dir / "similarity_matrix.csv", similarities)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.no_plot:
        plotted = plot_similarity_heatmap(similarities, output_dir / "similarity_heatmap.png")
        if not plotted:
            reporter.write()
            reporter.write("Plot skipped: Matplotlib is not installed.")
            reporter.write("Install it with: conda install matplotlib")

    reporter.write()
    reporter.write(f"Results saved to: {output_dir}")
    reporter.save(output_dir / "console_output.txt")


if __name__ == "__main__":
    main()
