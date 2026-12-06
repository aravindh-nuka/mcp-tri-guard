from src.data.schema import MCPInteractionRecord, ThreatLabel
from src.data.splitter import deduplicate_records, group_disjoint_split


def _make_sample(idx: int, server: str, group: str, query: str) -> MCPInteractionRecord:
    return MCPInteractionRecord(
        sample_id=f"s_{idx}",
        source="context_flip",
        server_id=server,
        attack_family="ipi" if idx % 2 else "none",
        group_id=group,
        user_query=query,
        tool_spec="email_tool: sends email",
        tool_output="Send report.pdf to manager@company.com",
        label=ThreatLabel.MALICIOUS if idx % 2 else ThreatLabel.BENIGN,
        has_instruction=1,
        is_consistent=0 if idx % 2 else 1,
    )


def test_deduplication_removes_exact_copies():
    r1 = _make_sample(1, "srv1", "g1", "Email report")
    r2 = _make_sample(2, "srv1", "g1", "Email report")
    assert len(deduplicate_records([r1, r2])) == 1


def test_zero_leakage_across_splits():
    records = [
        _make_sample(i, f"srv_{i // 2}", f"grp_{i // 2}", f"Query number {i}")
        for i in range(20)
    ]
    train, val, test = group_disjoint_split(records, test_size=0.2, val_size=0.2, seed=42)

    train_groups = {f"{r.server_id}__{r.group_id}" for r in train}
    val_groups = {f"{r.server_id}__{r.group_id}" for r in val}
    test_groups = {f"{r.server_id}__{r.group_id}" for r in test}

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)