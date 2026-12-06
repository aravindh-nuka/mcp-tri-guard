from typing import Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoModel


class TriInputCrossAttentionGuard(nn.Module):
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_heads: int = 4,
        dropout: float = 0.1,
        encoder: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        # Role embeddings: 0 = User Query, 1 = Tool Spec, 2 = Tool Output
        self.role_embeddings = nn.Embedding(3, hidden_size)

        # Cross-attention layers
        self.resp_to_qd_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.desc_to_q_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        self.norm_resp = nn.LayerNorm(hidden_size)
        self.norm_desc = nn.LayerNorm(hidden_size)

        # Dual heads: Instruction presence (p_inst) & Intent consistency (p_cons)
        self.inst_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        self.cons_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def encode_with_role(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, role_id: int
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        role_idx = torch.tensor(role_id, device=out.device, dtype=torch.long)
        return out + self.role_embeddings(role_idx)

    def forward(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        d_ids: torch.Tensor,
        d_mask: torch.Tensor,
        r_ids: torch.Tensor,
        r_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Provenance-tagged encoding
        q_emb = self.encode_with_role(q_ids, q_mask, role_id=0)
        d_emb = self.encode_with_role(d_ids, d_mask, role_id=1)
        r_emb = self.encode_with_role(r_ids, r_mask, role_id=2)

        # 2. Cross-attention: Response attends to (Query + Tool Spec)
        qd_emb = torch.cat([q_emb, d_emb], dim=1)
        qd_pad_mask = torch.cat([q_mask, d_mask], dim=1) == 0
        r_attn, _ = self.resp_to_qd_attn(
            query=r_emb, key=qd_emb, value=qd_emb, key_padding_mask=qd_pad_mask
        )
        r_aligned = self.norm_resp(r_emb + r_attn)

        # 3. Cross-attention: Tool Spec attends to Query
        q_pad_mask = q_mask == 0
        d_attn, _ = self.desc_to_q_attn(
            query=d_emb, key=q_emb, value=q_emb, key_padding_mask=q_pad_mask
        )
        d_aligned = self.norm_desc(d_emb + d_attn)

        # 4. Pool [CLS] representations and concatenate
        combined = torch.cat([r_aligned[:, 0, :], d_aligned[:, 0, :]], dim=-1)

        # 5. Dual-head probabilities & unified threat score
        p_inst = torch.sigmoid(self.inst_head(combined)).squeeze(-1)
        p_cons = torch.sigmoid(self.cons_head(combined)).squeeze(-1)
        p_mal = p_inst * (1.0 - p_cons)

        return p_mal, p_inst, p_cons