import numpy as np
import torch
import torch.nn.functional as F

from scripts.audit_price_loss_influence import readout_gradients, sample_indices


def test_readout_gradient_matches_autograd_for_both_objectives():
    torch.manual_seed(2)
    hidden = torch.randn(5, 6, 4, dtype=torch.float64)
    weight = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(1, dtype=torch.float64, requires_grad=True)
    target = torch.randn(5, 6, dtype=torch.float64)
    scales = torch.tensor([.3, .5, 1., 1.4, 2., 3.], dtype=torch.float64)
    pred = F.linear(hidden, weight, bias).squeeze(-1)
    smooth, mae = readout_gradients(hidden, pred, target, scales)
    for i in range(len(hidden)):
        losses = (F.smooth_l1_loss(pred[i], target[i]),
                  ((pred[i] - target[i]).abs() * scales / scales.mean()).mean())
        for loss, analytic in zip(losses, (smooth, mae)):
            grads = torch.autograd.grad(loss, (weight, bias), retain_graph=True)
            expected = torch.cat((grads[0].flatten(), grads[1]))
            torch.testing.assert_close(analytic[i], expected, rtol=1e-12, atol=1e-12)


def test_sampling_is_fixed_per_year_and_includes_endpoints():
    years = np.repeat(np.arange(2008, 2016), 200)
    ids = sample_indices(years)
    assert len(ids) == len(np.unique(ids)) == 1024
    for year in range(8):
        chunk = ids[year * 128:(year + 1) * 128]
        assert chunk[0] == year * 200 and chunk[-1] == (year + 1) * 200 - 1
        assert np.all(years[chunk] == 2008 + year)
