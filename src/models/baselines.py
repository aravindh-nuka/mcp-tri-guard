import json
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from src.data.schema import MCPInteractionRecord


def load_jsonl(path: Path) -> List[MCPInteractionRecord]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(MCPInteractionRecord.model_validate_json(line))
    return records


def to_binary_labels(records: List[MCPInteractionRecord]) -> np.ndarray:
    # 0 = BENIGN, 1 = MALICIOUS/SUSPICIOUS for binary baseline comparison
    return np.array([0 if r.label == 0 else 1 for r in records])


def extract_text(records: List[MCPInteractionRecord], mode: str) -> List[str]:
    if mode == "tool_only":
        return [f"{r.tool_spec} {r.tool_output}" for r in records]
    elif mode == "joined":
        return [f"QUERY: {r.user_query} TOOL: {r.tool_spec} OUTPUT: {r.tool_output}" for r in records]
    raise ValueError(f"Unknown mode: {mode}")


def compute_context_flip_accuracy(
    records: List[MCPInteractionRecord], preds: np.ndarray
) -> float:
    grouped = defaultdict(list)
    for rec, pred in zip(records, preds):
        true_bin = 0 if rec.label == 0 else 1
        grouped[rec.group_id].append((true_bin, int(pred)))

    if not grouped:
        return 0.0

    correct_pairs = 0
    for gid, items in grouped.items():
        # A pair scores 1 only if EVERY item in the context-flip group is predicted correctly
        if all(t == p for t, p in items):
            correct_pairs += 1
    return correct_pairs / len(grouped)


def evaluate_baseline(
    name: str,
    mode: str,
    train_recs: List[MCPInteractionRecord],
    test_recs: List[MCPInteractionRecord],
    cf_recs: List[MCPInteractionRecord],
) -> None:
    X_train = extract_text(train_recs, mode)
    y_train = to_binary_labels(train_recs)

    X_test = extract_text(test_recs, mode)
    y_test = to_binary_labels(test_recs)

    X_cf = extract_text(cf_recs, mode)

    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    clf.fit(X_train, y_train)

    test_preds = clf.predict(X_test)
    macro_f1 = f1_score(y_test, test_preds, average="macro")

    cm = confusion_matrix(y_test, test_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    cf_preds = clf.predict(X_cf)
    cf_acc = compute_context_flip_accuracy(cf_recs, cf_preds)

    print(f"\n=== {name} ===")
    print(f"  Test Macro F1        : {macro_f1:.4f}")
    print(f"  Test FPR             : {fpr:.4f} (FP={fp}, TN={tn})")
    print(f"  Context-Flip Pair Acc: {cf_acc:.4f} ({int(cf_acc * len(set(r.group_id for r in cf_recs)))}/{len(set(r.group_id for r in cf_recs))} pairs)")


def main() -> None:
    train_recs = load_jsonl(Path("data/processed/train.jsonl"))
    test_recs = load_jsonl(Path("data/processed/test.jsonl"))
    cf_recs = load_jsonl(Path("data/context_flip/context_flip.jsonl"))

    evaluate_baseline("Baseline 1: Tool-Only (Single-Input TF-IDF + LR)", "tool_only", train_recs, test_recs, cf_recs)
    evaluate_baseline("Baseline 2: Joined-Input (Flat Concat TF-IDF + LR)", "joined", train_recs, test_recs, cf_recs)


if __name__ == "__main__":
    main()