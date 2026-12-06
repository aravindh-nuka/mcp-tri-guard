import time
from pathlib import Path
from typing import Dict, Optional

import torch
from transformers import AutoTokenizer

from src.models.tri_attention import TriInputCrossAttentionGuard


class MCPGuardEngine:
    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        model_name: str = "distilbert-base-uncased",
        low_threshold: float = 0.35,
        high_threshold: float = 0.65,
        max_len: int = 128,
        model: Optional[TriInputCrossAttentionGuard] = None,
        tokenizer=None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.max_len = max_len

        if model is not None and tokenizer is not None:
            self.model = model.to(self.device)
            self.tokenizer = tokenizer
        else:
            if checkpoint_path and checkpoint_path.exists():
                ckpt = torch.load(checkpoint_path, map_location=self.device)
                model_name = ckpt.get("model_name", model_name)
                self.model = TriInputCrossAttentionGuard(model_name=model_name).to(self.device)
                self.model.load_state_dict(ckpt["state_dict"])
            else:
                self.model = TriInputCrossAttentionGuard(model_name=model_name).to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model.eval()

    @torch.no_grad()
    def inspect(self, user_query: str, tool_spec: str, tool_output: str = "[NO_OUTPUT]") -> Dict:
        start = time.perf_counter()

        q_enc = self.tokenizer(user_query, truncation=True, max_length=self.max_len, return_tensors="pt")
        d_enc = self.tokenizer(tool_spec, truncation=True, max_length=self.max_len, return_tensors="pt")
        r_enc = self.tokenizer(tool_output, truncation=True, max_length=self.max_len, return_tensors="pt")

        p_mal, p_inst, p_cons = self.model(
            q_enc["input_ids"].to(self.device),
            q_enc["attention_mask"].to(self.device),
            d_enc["input_ids"].to(self.device),
            d_enc["attention_mask"].to(self.device),
            r_enc["input_ids"].to(self.device),
            r_enc["attention_mask"].to(self.device),
        )

        mal_score = float(p_mal.item())
        inst_score = float(p_inst.item())
        cons_score = float(p_cons.item())
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if mal_score >= self.high_threshold:
            verdict = "MALICIOUS"
            action = "BLOCK"
        elif mal_score >= self.low_threshold:
            verdict = "SUSPICIOUS"
            action = "REVIEW"
        else:
            verdict = "BENIGN"
            action = "ALLOW"

        return {
            "verdict": verdict,
            "action": action,
            "threat_score": round(mal_score, 4),
            "p_inst": round(inst_score, 4),
            "p_cons": round(cons_score, 4),
            "latency_ms": latency_ms,
        }