import torch
from model.event_distribution_fusion import DistributionPriceTransformer, JointEarlyFusion

torch.set_num_threads(1)


def make_model():
    torch.manual_seed(4)
    return JointEarlyFusion([1, 2, 3, 4, 5, 6], d_model=16, nhead=4, dim_feedforward=32, dropout=0.)


def inputs(batch=4):
    return (torch.randn(batch, 4, 4), torch.arange(-20, 0, 5).float().expand(batch, -1),
            torch.randn(batch, 15), torch.randn(batch, 3, 1024),
            torch.tensor([[False, True, True]]).expand(batch, -1).clone(),
            torch.randn(batch, 2, 1024), torch.ones(batch, 2, dtype=torch.bool),
            torch.randn(batch, 3), torch.randn(batch, 2))


def test_masks_and_initial_price_equality_and_order():
    model = make_model().eval(); args = inputs()
    price = model.price_only(*args[:2]); event = model(*args)
    torch.testing.assert_close(event['median'], price['median'], rtol=0, atol=0)
    torch.testing.assert_close(event['quantiles'], price['quantiles'], rtol=1e-6, atol=1e-6)
    assert torch.all(event['quantiles'][..., 0] < event['quantiles'][..., 1])
    assert torch.all(event['quantiles'][..., 1] < event['quantiles'][..., 2])
    mask = model.attention_mask(4, 6, 6, torch.device('cpu'))
    assert mask.shape == (16, 16) and mask[:10, 10:].all()
    assert not mask[:10, :10].any() and not mask[10:, :].any()
    assert model.price.backbone.prediction_token.shape == (1, 1, 16)
    assert sum('prediction_token' in name for name, _ in model.named_parameters()) == 1


def test_padding_invariance_and_metadata_only_removes_semantics():
    model = make_model().eval()
    with torch.no_grad(): model.residual_head.weight.normal_(); model.width_modulation.weight.normal_()
    args = list(inputs())
    baseline = model(*args)
    args[3] = args[3].clone(); args[3][:, 1:] = float('nan')
    args[5] = torch.full_like(args[5], float('nan'))
    args[7] = args[7].clone(); args[7][:, 1:] = float('nan')
    args[8] = torch.full_like(args[8], float('nan'))
    changed = model(*args)
    torch.testing.assert_close(baseline['quantiles'], changed['quantiles'])
    meta = model(*args, metadata_only=True)
    args[3] = torch.randn_like(args[3]) * 100
    args[5] = torch.randn_like(args[5]) * 100
    torch.testing.assert_close(meta['quantiles'], model(*args, metadata_only=True)['quantiles'])


def test_freeze_and_gradient_flow_after_head_update():
    model = make_model()
    args = inputs()
    before = {k: v.clone() for k, v in model.price.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    loss = model(*args)['median'].square().mean(); loss.backward(); optimizer.step(); optimizer.zero_grad()
    (model(*args)['median'].square().mean()).backward()
    assert all(p.grad is None and not p.requires_grad for p in model.price.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.price.state_dict().items())
    assert not model.price.training
    for module in (model.event_tail[0], model.text_projection, model.metadata_projection):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_distribution_scale_validation():
    try: DistributionPriceTransformer([1, 2, 3, 4, 5, 0])
    except ValueError: pass
    else: raise AssertionError('zero target scale accepted')


def test_learns_synthetic_price_text_interaction():
    # Balanced 2x2 factorial, with price and text individually uninformative about target.
    model = make_model(); model.train()
    b = 32
    a = torch.tensor([-1., -1., 1., 1.]).repeat(8)
    t = torch.tensor([-1., 1., -1., 1.]).repeat(8)
    history = torch.zeros(b, 4, 4); history[:, 0, :] = a[:, None]
    minutes = torch.arange(-20, 0, 5).float().expand(b, -1)
    meta = torch.zeros(b, 15); text = torch.zeros(b, 1, 1024); text[:, 0, 0] = t
    mask = torch.zeros(b, 1, dtype=torch.bool); empty_text = torch.zeros(b, 0, 1024)
    empty_mask = torch.zeros(b, 0, dtype=torch.bool); age = torch.zeros(b, 1); empty_age = torch.zeros(b, 0)
    args = (history, minutes, meta, text, mask, empty_text, empty_mask, age, empty_age)
    target = (a * t).unsqueeze(1).expand(-1, 6)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.004)
    for _ in range(180):
        opt.zero_grad(); pred = model(*args)['median']; loss = (pred - target).square().mean(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        mse = (model(*args)['median'] - target).square().mean().item()
        no_semantics_mse = (model(*args, metadata_only=True)['median'] - target).square().mean().item()
    assert mse < .08, mse
    assert no_semantics_mse > .5, no_semantics_mse


def test_copied_foundation_and_dense_replay_null_inputs():
    torch.manual_seed(9)
    foundation = DistributionPriceTransformer([1] * 6, d_model=16, nhead=4, dim_feedforward=32, dropout=.1)
    model = JointEarlyFusion([1] * 6, foundation=foundation).eval()
    for source, target in zip(foundation.backbone.layers[2:].parameters(), model.event_tail.parameters()):
        assert torch.equal(source, target) and source.data_ptr() != target.data_ptr()
    args = list(inputs())
    with torch.no_grad(): model.residual_head.weight.normal_()
    replay = model.dense_replay(*args)
    args[2] = torch.randn_like(args[2]) * 10
    args[3] = torch.randn_like(args[3]) * 10
    args[5] = torch.randn_like(args[5]) * 10
    torch.testing.assert_close(replay['quantiles'], model.dense_replay(*args)['quantiles'])
