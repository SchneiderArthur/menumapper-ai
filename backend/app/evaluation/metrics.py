from __future__ import annotations
from app.services.cleaning import clean_name


def _same_group(name_a: str, name_b: str, groups: list[dict]) -> bool:
    ca = clean_name(name_a)
    cb = clean_name(name_b)
    for group in groups:
        names = {clean_name(i["normalized_name"]) for i in group["items"]}
        if ca in names and cb in names:
            return True
    return False


def evaluate(annotated_pairs: list[dict], groups: list[dict]) -> dict:
    tp = fp = fn = tn = 0

    for pair in annotated_pairs:
        predicted = _same_group(pair["name_a"], pair["name_b"], groups)
        expected = pair["is_same"]

        if expected and predicted:
            tp += 1
        elif not expected and predicted:
            fp += 1
        elif expected and not predicted:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "total_pairs": len(annotated_pairs),
    }
