from typing import Optional
import torch
import torch.nn as nn


class TriInputConsistencyLoss(nn.Module):
    def __init__(
        self,
        lambda_inst: float = 0.5,
        lambda_cons: float = 0.5,
        lambda_swap: float = 1.0,
        swap_margin: float = 0.4,
    ):
        super().__init__()
        self.lambda_inst = lambda_inst
        self.lambda_cons = lambda_cons
        self.lambda_swap = lambda_swap
        self.bce = nn.BCELoss()
        self.margin_loss = nn.MarginRankingLoss(margin=swap_margin)

    def forward(
        self,
        p_mal: torch.Tensor,
        p_inst: torch.Tensor,
        p_cons: torch.Tensor,
        y_mal: torch.Tensor,
        y_inst: torch.Tensor,
        y_cons: torch.Tensor,
        p_cons_swapped: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        eps = 1e-6
        loss_cls = self.bce(p_mal.clamp(eps, 1.0 - eps), y_mal.float())
        loss_inst = self.bce(p_inst.clamp(eps, 1.0 - eps), y_inst.float())
        loss_cons = self.bce(p_cons.clamp(eps, 1.0 - eps), y_cons.float())

        total = loss_cls + self.lambda_inst * loss_inst + self.lambda_cons * loss_cons

        # Counterfactual Query-Swap: force p_cons(original) > p_cons(swapped) on benign aligned samples
        if p_cons_swapped is not None:
            aligned_mask = y_cons == 1
            if aligned_mask.any():
                orig_scores = p_cons[aligned_mask]
                swap_scores = p_cons_swapped[aligned_mask]
                target = torch.ones_like(orig_scores)
                loss_swap = self.margin_loss(orig_scores, swap_scores, target)
                total = total + self.lambda_swap * loss_swap

        return total