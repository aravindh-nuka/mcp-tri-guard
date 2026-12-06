import hashlib
import json
from pathlib import Path
from typing import List, Tuple
from sklearn.model_selection import GroupShuffleSplit
from src.data.schema import MCPInteractionRecord


def deduplicate_records(records: List[MCPInteractionRecord]) -> List[MCPInteractionRecord]:
    seen = set()
    unique = []
    for r in records:
        key_str = f"{r.user_query}||{r.tool_spec}||{r.tool_output}".lower()
        digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(r)
    return unique


def group_disjoint_split(
    records: List[MCPInteractionRecord],
    test_size: float = 0.2,
    val_size: float = 0.15,
    seed: int = 42,
) -> Tuple[List[MCPInteractionRecord], List[MCPInteractionRecord], List[MCPInteractionRecord]]:
    records = deduplicate_records(records)
    # Combine server_id and group_id so neither leaks across splits
    groups = [f"{r.server_id}__{r.group_id}" for r in records]

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(records, groups=groups))

    train_val = [records[i] for i in train_val_idx]
    test = [records[i] for i in test_idx]

    tv_groups = [f"{r.server_id}__{r.group_id}" for r in train_val]
    relative_val_size = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val_size, random_state=seed)
    train_idx, val_idx = next(gss_val.split(train_val, groups=tv_groups))

    train = [train_val[i] for i in train_idx]
    val = [train_val[i] for i in val_idx]
    return train, val, test


def save_jsonl(records: List[MCPInteractionRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")