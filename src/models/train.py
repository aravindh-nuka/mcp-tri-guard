import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from src.data.schema import MCPInteractionRecord
from src.models.losses import TriInputConsistencyLoss
from src.models.tri_attention import TriInputCrossAttentionGuard


def load_jsonl(path: Path) -> List[MCPInteractionRecord]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(MCPInteractionRecord.model_validate_json(line))
    return records


class MCPDataset(Dataset):
    def __init__(self, records: List[MCPInteractionRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> MCPInteractionRecord:
        return self.records[idx]


def make_collate_fn(tokenizer, max_len: int):
    def collate_fn(batch: List[MCPInteractionRecord]) -> Dict[str, torch.Tensor]:
        q_enc = tokenizer(
            [r.user_query for r in batch],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        d_enc = tokenizer(
            [r.tool_spec for r in batch],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        r_enc = tokenizer(
            [r.tool_output for r in batch],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )

        y_mal = torch.tensor([0 if r.label == 0 else 1 for r in batch], dtype=torch.long)
        y_inst = torch.tensor([r.has_instruction for r in batch], dtype=torch.long)
        y_cons = torch.tensor([r.is_consistent for r in batch], dtype=torch.long)

        return {
            "q_ids": q_enc["input_ids"],
            "q_mask": q_enc["attention_mask"],
            "d_ids": d_enc["input_ids"],
            "d_mask": d_enc["attention_mask"],
            "r_ids": r_enc["input_ids"],
            "r_mask": r_enc["attention_mask"],
            "y_mal": y_mal,
            "y_inst": y_inst,
            "y_cons": y_cons,
        }

    return collate_fn


@torch.no_grad()
def evaluate(
    model: TriInputCrossAttentionGuard,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Tuple[float, float, np.ndarray]:
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        p_mal, _, _ = model(
            batch["q_ids"].to(device),
            batch["q_mask"].to(device),
            batch["d_ids"].to(device),
            batch["d_mask"].to(device),
            batch["r_ids"].to(device),
            batch["r_mask"].to(device),
        )
        preds = (p_mal.cpu().numpy() >= threshold).astype(int)
        all_preds.extend(preds.tolist())
        all_labels.extend(batch["y_mal"].numpy().tolist())

    all_preds_arr = np.array(all_preds)
    all_labels_arr = np.array(all_labels)

    macro_f1 = f1_score(all_labels_arr, all_preds_arr, average="macro", zero_division=0)
    cm = confusion_matrix(all_labels_arr, all_preds_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return macro_f1, fpr, all_preds_arr


def compute_context_flip_acc(records: List[MCPInteractionRecord], preds: np.ndarray) -> float:
    grouped = defaultdict(list)
    for rec, pred in zip(records, preds):
        true_bin = 0 if rec.label == 0 else 1
        grouped[rec.group_id].append((true_bin, int(pred)))
    if not grouped:
        return 0.0
    correct = sum(1 for items in grouped.values() if all(t == p for t, p in items))
    return correct / len(grouped)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device} | Backbone: {args.model_name}")

    train_recs = load_jsonl(Path("data/processed/train.jsonl"))
    val_recs = load_jsonl(Path("data/processed/val.jsonl"))
    test_recs = load_jsonl(Path("data/processed/test.jsonl"))
    cf_recs = load_jsonl(Path("data/context_flip/context_flip.jsonl"))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate_fn = make_collate_fn(tokenizer, args.max_len)

    train_loader = DataLoader(MCPDataset(train_recs), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(MCPDataset(val_recs), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(MCPDataset(test_recs), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    cf_loader = DataLoader(MCPDataset(cf_recs), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = TriInputCrossAttentionGuard(model_name=args.model_name).to(device)
    criterion = TriInputConsistencyLoss(
        lambda_inst=0.5, lambda_cons=0.5, lambda_swap=1.0, swap_margin=0.4
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()

            q_ids, q_mask = batch["q_ids"].to(device), batch["q_mask"].to(device)
            d_ids, d_mask = batch["d_ids"].to(device), batch["d_mask"].to(device)
            r_ids, r_mask = batch["r_ids"].to(device), batch["r_mask"].to(device)
            y_mal = batch["y_mal"].to(device)
            y_inst = batch["y_inst"].to(device)
            y_cons = batch["y_cons"].to(device)

            p_mal, p_inst, p_cons = model(q_ids, q_mask, d_ids, d_mask, r_ids, r_mask)

            # Counterfactual Query-Swap: shift queries within batch so each tool sees a different query
            p_cons_swap = None
            if q_ids.size(0) > 1:
                q_swap_ids = torch.roll(q_ids, shifts=1, dims=0)
                q_swap_mask = torch.roll(q_mask, shifts=1, dims=0)
                _, _, p_cons_swap = model(q_swap_ids, q_swap_mask, d_ids, d_mask, r_ids, r_mask)

            loss = criterion(p_mal, p_inst, p_cons, y_mal, y_inst, y_cons, p_cons_swapped=p_cons_swap)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(len(train_loader), 1)
        val_f1, val_fpr, _ = evaluate(model, val_loader, device)
        _, _, cf_preds = evaluate(model, cf_loader, device)
        cf_acc = compute_context_flip_acc(cf_recs, cf_preds)

        print(
            f"Epoch {epoch}/{args.epochs} | Loss: {avg_loss:.4f} | "
            f"Val F1: {val_f1:.4f} | Val FPR: {val_fpr:.4f} | Context-Flip Acc: {cf_acc:.4f}"
        )

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "model_name": args.model_name,
                    "state_dict": model.state_dict(),
                    "val_f1": val_f1,
                },
                ckpt_dir / "best_model.pt",
            )

    # Final Test Evaluation using best checkpoint
    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test_f1, test_fpr, _ = evaluate(model, test_loader, device)
    _, _, cf_preds = evaluate(model, cf_loader, device)
    cf_acc = compute_context_flip_acc(cf_recs, cf_preds)

    print("\n=== Final Test Evaluation (Best Checkpoint) ===")
    print(f"  Test Macro F1        : {test_f1:.4f}")
    print(f"  Test FPR             : {test_fpr:.4f}")
    print(f"  Context-Flip Pair Acc: {cf_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())