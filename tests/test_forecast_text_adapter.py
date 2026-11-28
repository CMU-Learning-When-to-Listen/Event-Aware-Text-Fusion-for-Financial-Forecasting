import pytest
import torch
from model.forecast_text_adapter import ForecastJointMLP, PriceQueryTextResidual


def fixture():
    queries = torch.randn(3, 6, 128)
    chunks = torch.randn(3, 4, 8)
    available = torch.tensor([[True, True, False, False], [True] * 4, [False] * 4])
    order = torch.arange(4).expand(3, -1).float()
    age = torch.zeros(3, 4)
    return queries, chunks, available, order, age


def test_residual_readers_start_at_exact_price_baseline():
    queries, chunks, available, order, age = fixture()
    readers = [(ForecastJointMLP(text_dim=8), (queries, chunks.mean(1))),
               (PriceQueryTextResidual(text_dim=8), (queries, chunks, available, order, age))]
    for reader, args in readers:
        result = reader(*args)
        assert result.shape == (3, 6)
        torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)


def test_unavailable_text_and_metadata_cannot_change_forecasts():
    queries, chunks, available, order, age = fixture()
    reader = PriceQueryTextResidual(text_dim=8, dropout=0).eval()
    with torch.no_grad():
        reader.readout[-1].weight.fill_(.1)
    expected = reader(queries, chunks, available, order, age)
    altered = chunks.clone(); altered[~available] = float('nan')
    altered_order = order.clone(); altered_order[~available] = float('nan')
    altered_age = age.clone(); altered_age[~available] = -100
    actual = reader(queries, altered, available, altered_order, altered_age)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[-1], torch.zeros(6), rtol=0, atol=0)


def test_available_future_text_is_rejected():
    queries, chunks, available, order, age = fixture()
    age[0, 0] = -1
    with pytest.raises(ValueError, match='future'):
        PriceQueryTextResidual(text_dim=8)(queries, chunks, available, order, age)


def test_gradients_reach_queries_text_projection_and_attention_after_readout_moves():
    queries, chunks, available, order, age = fixture()
    queries.requires_grad_(); chunks.requires_grad_()
    reader = PriceQueryTextResidual(text_dim=8, dropout=0)
    with torch.no_grad():
        reader.readout[-1].weight.fill_(.1)
    reader(queries, chunks, available, order, age).square().mean().backward()
    assert torch.isfinite(queries.grad).all() and queries.grad.abs().sum() > 0
    assert torch.isfinite(chunks.grad).all() and chunks.grad[available].abs().sum() > 0
    assert chunks.grad[~available].abs().sum() == 0
    for group in [reader.query_projection, reader.text_projection, reader.attention]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in group.parameters())
        assert sum(p.grad.abs().sum() for p in group.parameters()) > 0
