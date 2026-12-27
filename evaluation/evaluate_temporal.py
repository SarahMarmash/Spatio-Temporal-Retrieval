import json
from collections import Counter
from src.extraction.temporal import extract_temporal_expressions


def key(e):
    return e["text"].strip().lower()


def norm(e):
    return key(e), e.get("value"), e.get("start_date"), e.get("end_date")


def evaluate_temporal(sample):
    tp = fp = fn = correct = 0

    for article in sample:
        gold = article["ground_truth"]

        pred = extract_temporal_expressions(
            (article["title"] or "") + "\n" + (article["content"] or ""),
            article["date"]
        )

        g = Counter(map(key, gold))
        p = Counter(map(key, pred))

        tp += (g & p).total()
        fp += (p - g).total()
        fn += (g - p).total()

        correct += (
            Counter(map(norm, gold)) & Counter(map(norm, pred))
        ).total()

    return {
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "Normalization": correct / max(tp, 1)
    }

if __name__ == "__main__":
    sample = json.load(open("data/processed/temporal_evaluation_holdout.json"))

    articles = {
        str(a["id"]): a
        for a in map(json.loads, open("data/processed/articles.jsonl"))
    }

    sample = [{**articles[str(a["id"])], **a} for a in sample]

    results = evaluate_temporal(sample)

    print("Articles tested:", len(sample))

    for metric, score in results.items():
        print(f"{metric}: {score:.2%}")