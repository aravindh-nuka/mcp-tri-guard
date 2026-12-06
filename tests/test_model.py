import torch
from transformers import BertConfig, BertModel

from src.models.losses import TriInputConsistencyLoss
from src.models.tri_attention import TriInputCrossAttentionGuard


def _build_tiny_model() -> TriInputCrossAttentionGuard:
    config = BertConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    )
    tiny_encoder = BertModel(config)
    return TriInputCrossAttentionGuard(num_heads=2, encoder=tiny_encoder)


def test_forward_shapes_and_formula():
    model = _build_tiny_model()
    batch_size, seq_len = 4, 10

    q_ids = torch.randint(0, 100, (batch_size, seq_len))
    d_ids = torch.randint(0, 100, (batch_size, seq_len))
    r_ids = torch.randint(0, 100, (batch_size, seq_len))
    mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    p_mal, p_inst, p_cons = model(q_ids, mask, d_ids, mask, r_ids, mask)

    assert p_mal.shape == (batch_size,)
    assert p_inst.shape == (batch_size,)
    assert p_cons.shape == (batch_size,)
    assert torch.all((p_mal >= 0.0) & (p_mal <= 1.0))
    assert torch.allclose(p_mal, p_inst * (1.0 - p_cons), atol=1e-6)


def test_loss_and_backward_gradients():
    model = _build_tiny_model()
    criterion = TriInputConsistencyLoss()
    batch_size, seq_len = 4, 8

    q_ids = torch.randint(0, 100, (batch_size, seq_len))
    q_swap_ids = torch.roll(q_ids, shifts=1, dims=0)
    d_ids = torch.randint(0, 100, (batch_size, seq_len))
    r_ids = torch.randint(0, 100, (batch_size, seq_len))
    mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    p_mal, p_inst, p_cons = model(q_ids, mask, d_ids, mask, r_ids, mask)
    _, _, p_cons_swap = model(q_swap_ids, mask, d_ids, mask, r_ids, mask)

    y_mal = torch.tensor([0, 1, 0, 1])
    y_inst = torch.tensor([1, 1, 0, 1])
    y_cons = torch.tensor([1, 0, 1, 0])

    loss = criterion(p_mal, p_inst, p_cons, y_mal, y_inst, y_cons, p_cons_swapped=p_cons_swap)
    loss.backward()

    assert loss.item() > 0.0
    assert model.role_embeddings.weight.grad is not None