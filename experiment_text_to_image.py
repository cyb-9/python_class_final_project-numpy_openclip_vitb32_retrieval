from test import Test


TOP_K = 3

LABELED_QUERIES = [
    ("a panda relaxing", "n24_017ea726-ccc3-5ace-840d-11dac408bbea"),
    ("a vintage automobile", "n24_013f8125-c120-525a-89c1-e12d6ae07bc6"),
    ("birds flying over a field", "n24_0765c4df-9090-5263-89d6-609b7c035f9d"),
    ("ice cream dessert", "n24_0001e992-dc11-5150-88f8-950f63d314c1"),
    ("two businessmen posing for a portrait", "n24_0008f3ae-3f53-53e7-8439-163c0024c186"),
]

OOD_QUERIES = ["a basketball player"]


def main():
    lab = Test()
    all_queries = [query for query, _ in LABELED_QUERIES] + OOD_QUERIES
    text_features = lab.model.encode_text(all_queries)
    score_matrix = lab.model.similarity(lab.images, text_features)

    correct = 0
    print("=" * 72)
    print("Text-to-Image Retrieval Experiment")
    print("=" * 72)

    for query_index, query in enumerate(all_queries):
        scores = score_matrix[:, query_index]
        order = lab.model.rank(scores)
        first, second = int(order[0]), int(order[1])
        margin = float(scores[first] - scores[second])

        if query_index < len(LABELED_QUERIES):
            expected_id = LABELED_QUERIES[query_index][1]
            is_correct = lab.gallery[first]["article_id"] == expected_id
            correct += int(is_correct)
            status = "CORRECT" if is_correct else "WRONG"
        else:
            status = "OOD: excluded from accuracy"

        print(f"\nQuery: {query}")
        print(f"Status: {status}")
        print(f"Top-1 score: {float(scores[first]):.4f}")
        print(f"Top-2 score: {float(scores[second]):.4f}")
        print(f"Top-1/Top-2 margin: {margin:.4f}")
        print(f"Top-{TOP_K} results:")

        for rank, index in enumerate(order[:TOP_K], 1):
            index = int(index)
            print(
                f"  {rank}. score={float(scores[index]):.4f} | "
                f"{lab.gallery[index]['headline']}"
            )

    total = len(LABELED_QUERIES)
    print("\n" + "=" * 72)
    print(f"Correct Top-1: {correct}/{total}")
    print(f"Top-1 Accuracy: {correct / total:.2%}")
    print("OOD queries are not included in accuracy.")
    print("=" * 72)


if __name__ == "__main__":
    main()
