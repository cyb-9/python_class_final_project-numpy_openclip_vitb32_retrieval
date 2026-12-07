from pathlib import Path

from test import Test


TOP_K = 3
ROOT = Path(__file__).resolve().parent

IMAGE_CASES = [
    (
        "n24_0008f3ae-3f53-53e7-8439-163c0024c186.jpg",
        "n24_0008f3ae-3f53-53e7-8439-163c0024c186",
    ),
    (
        "n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg",
        "n24_013f8125-c120-525a-89c1-e12d6ae07bc6",
    ),
    (
        "n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg",
        "n24_017ea726-ccc3-5ace-840d-11dac408bbea",
    ),
    (
        "n24_020d509f-5f3d-5715-8d16-acafa9d4a034.jpg",
        "n24_020d509f-5f3d-5715-8d16-acafa9d4a034",
    ),
    (
        "n24_03abf0c4-9202-55fc-abf2-2e2f3427b322.jpg",
        "n24_03abf0c4-9202-55fc-abf2-2e2f3427b322",
    ),
]


def main():
    lab = Test()
    correct = 0
    print("=" * 72)
    print("Image-to-Text Retrieval Experiment")
    print("=" * 72)

    for filename, expected_id in IMAGE_CASES:
        image_path = ROOT / "demo_data" / "images" / filename
        image_feature = lab.model.encode_image(image_path)
        scores = lab.model.similarity(image_feature, lab.texts)[0]
        order = lab.model.rank(scores)
        first, second = int(order[0]), int(order[1])
        is_correct = lab.gallery[first]["article_id"] == expected_id
        correct += int(is_correct)
        margin = float(scores[first] - scores[second])

        print(f"\nImage: {filename}")
        print(f"Status: {'CORRECT' if is_correct else 'WRONG'}")
        print(f"Top-1 score: {float(scores[first]):.4f}")
        print(f"Top-2 score: {float(scores[second]):.4f}")
        print(f"Top-1/Top-2 margin: {margin:.4f}")
        print(f"Top-{TOP_K} results:")

        for rank, index in enumerate(order[:TOP_K], 1):
            index = int(index)
            row = lab.gallery[index]
            print(f"  {rank}. score={float(scores[index]):.4f} | {row['headline']}")

    total = len(IMAGE_CASES)
    print("\n" + "=" * 72)
    print(f"Correct Top-1: {correct}/{total}")
    print(f"Top-1 Accuracy: {correct / total:.2%}")
    print("=" * 72)


if __name__ == "__main__":
    main()
