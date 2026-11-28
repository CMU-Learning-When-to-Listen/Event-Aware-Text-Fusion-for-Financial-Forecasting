"""Tests distinguish positional variation, input dependence and weight updates."""
import numpy as np
import pytest
import torch

from model.prediction_token_transformer import PredictionTokenTransformer
from scripts.diagnose_calendar_representation import (counterfactuals, date_uniform_indices,
    diagnose, hidden_statistics)


def test_rank_does_not_count_fixed_position_encoding_as_sample_information():
    position = torch.arange(35 * 8, dtype=torch.float32).reshape(1, 35, 8)
    stats = hidden_statistics(position.expand(5, -1, -1))
    assert stats['uncentered_rms'] > 0
    assert stats['sample_centered_rms'] == 0
    assert stats['effective_rank_entropy'] == 0
    # A sample-dependent scalar times one feature direction has one-dimensional rank.
    rank_one = position + torch.arange(5).reshape(5, 1, 1) * torch.arange(8).reshape(1, 1, 8)
    assert hidden_statistics(rank_one)['effective_rank_participation'] == pytest.approx(1.)


def test_date_uniform_selection_is_one_middle_anchor_per_selected_date():
    times = np.array(['2010-01-04T10:00', '2010-01-04T11:00', '2010-01-04T12:00',
                      '2010-01-05T10:00', '2010-01-06T10:00', '2010-01-06T11:00'],
                     dtype='datetime64[m]')
    np.testing.assert_array_equal(date_uniform_indices(times, 2), [1, 5])
    np.testing.assert_array_equal(date_uniform_indices(times, 20), [1, 3, 5])
    with pytest.raises(ValueError):
        date_uniform_indices(times, 1)


def test_transformations_hold_or_permute_time_as_declared():
    torch.manual_seed(7)
    model = PredictionTokenTransformer(d_model=16, depth=2, nhead=4,
                                       dim_feedforward=32, dropout=0).eval()
    history = torch.randn(3, 4, 7)
    minutes = torch.arange(-30, 5, 5).expand(3, -1).float()
    conditions = counterfactuals(history, minutes)
    assert torch.equal(conditions['next_selected_date_history_fixed_PE'][0][0], history[1])
    assert torch.equal(conditions['reverse_values_fixed_PE'][1], minutes)
    with torch.no_grad():
        original = model(history, minutes)
        paired = model(*conditions['reverse_history_and_PE_pairs'])
        reversed_values = model(*conditions['reverse_values_fixed_PE'])
    torch.testing.assert_close(paired, original, atol=2e-6, rtol=2e-6)
    assert (reversed_values - original).abs().max() > 1e-6


def test_diagnostics_reach_all_blocks_without_changing_weights():
    torch.manual_seed(9)
    torch.set_num_threads(2)
    model = PredictionTokenTransformer(d_model=16, depth=2, nhead=4,
                                       dim_feedforward=32, dropout=.1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    history, truth = torch.randn(4, 4, 7), torch.randn(4, 6)
    minutes = torch.arange(-30, 5, 5).expand(4, -1).float()
    result, private = diagnose(model, history, minutes, truth, 2., torch.ones(6), 2)
    assert result['gradients']['finite_input_gradients']
    for name in ['input_embedding', 'prediction_token', 'layers.0', 'layers.1', 'final_norm', 'readout']:
        assert result['gradients']['modules'][name]['gradient_l2'] > 0
        assert result['gradients']['modules'][name]['finite']
    assert result['interventions']['reverse_history_and_PE_pairs']['prediction_delta_max_abs_bp'] < 2e-6
    assert private['baseline_prediction_bp'].shape == (4, 6)
    assert result['hidden']['layer_2']['future']['shape'] == [4, 6, 16]
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
