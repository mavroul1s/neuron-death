"""Numerical, operator and comparator checks for the revision."""
import copy
import numpy as np
import pytest
import torch

from scripts.revision_cifar_methods import recycler_for
from scripts.revision_cifar_cnn_cbp import DEFAULT_REFERENCE, native_adam
from scripts.revision_cifar_fuzzy_deferral import DeferralProbe, random_reset_ids
from src.fuzzy_threshold import FuzzyThresholdConfig, FuzzyThresholdMonitor
from src.interventions import Recycler, RecyclerConfig
from src.models import MLP, SmallCNN
from src.probes import fuzzy_snr_thresholds


@pytest.mark.parametrize("mode,lower", [("fuzzy_early",.1),("fuzzy_gradient_zero",0.)])
def test_submitted_and_candidate_partition_and_monotonicity(mode, lower):
    age, ratio = np.meshgrid(np.arange(0,2001,10),np.linspace(0,2,101),indexing="ij")
    g = ratio.ravel()
    t = np.full(g.shape,1000)
    d = fuzzy_snr_thresholds(age.ravel(),t,g,np.ones_like(g),np.ones_like(g,bool),mode=mode)
    u = np.clip(age.ravel()/1000-.5,0,1)
    v = np.clip((g-lower)/(1-lower),0,1)
    # Archived columns are low/declining, prolonged/declining, low/retained, prolonged/retained.
    oracle = np.stack(((1-u)*(1-v),u*(1-v),(1-u)*v,u*v),axis=1)
    np.testing.assert_allclose(d["rule_weights"],oracle,atol=1e-14)
    np.testing.assert_allclose(oracle.sum(1),1)
    m = d["multiplier"].reshape(age.shape)
    np.testing.assert_allclose(m.ravel(),1-.25*u*(1-v))
    assert m.min() == .75 and m.max() == 1
    assert (np.diff(m,axis=0)<=1e-14).all() and (np.diff(m,axis=1)>=-1e-14).all()
    assert d["selected"].reshape(age.shape)[:,0].nonzero()[0][0]*10==900


def test_degenerate_ratios_rounding_and_threshold_floor():
    d = fuzzy_snr_thresholds([899,900,100,20200],[1000,1000,100,20000],
        [0,0,1e-300,1],[0,0,2e-300,1], [True]*4,mode="fuzzy_early")
    np.testing.assert_array_equal(d["effective_threshold"],[901,900,100,20000])
    np.testing.assert_array_equal(d["selected"],[False,True,True,True])
    np.testing.assert_allclose(d["gradient_ratio"],[0,0,.5,1])
    for key in range(4):
        fields = [[100.],[1000.],[1.],[1.]]
        fields[key] = [np.nan]
        with pytest.raises(ValueError):
            fuzzy_snr_thresholds(*fields,[True],mode="fuzzy_early")


def test_cifar_age_control_is_gradient_invariant_and_shares_recovery():
    model = SmallCNN(channels=[4, 4, 4], fc_dims=[8, 8], kernel_size=5)
    plan = dict(recovery_boost=2.0, recovery_steps=100, age_only_gain=0.25, recovery_snr_eta=0.04)
    full, age, base = [recycler_for(arm, model, 491, plan, None) for arm in ("full", "age", "recovery")]
    for recycler in (full, age, base):
        assert recycler.cfg.recovery_boost == 2.0
        assert recycler.cfg.recovery_steps == 100
        assert recycler.cfg.zero_outgoing_after_event
    assert full.threshold_monitor.cfg.mode == "fuzzy_early"
    assert age.threshold_monitor.cfg.mode == "age_only_early"
    assert age.threshold_monitor.cfg.gain == 0.25
    assert base.threshold_monitor is None
    assert base.cfg.snr_eta == 0.04
    config = age.threshold_monitor.cfg
    for short in ([0], [1]):
        threshold = fuzzy_snr_thresholds([990], [1000], short, [1], [True], mode=config.mode, gain=config.gain)
        assert threshold["effective_threshold"].tolist() == [939]


def test_relu_and_gelu_cnn_start_with_identical_parameters_but_differ_on_negative_gradients():
    nets = [SmallCNN(channels=[4, 4, 4], fc_dims=[8, 8], kernel_size=5, activation=activation,
                     generator=torch.Generator().manual_seed(7)) for activation in ("relu", "gelu")]
    assert all(torch.equal(left, right) for left, right in zip(*[net.parameters() for net in nets], strict=True))
    for net in nets:
        value = torch.tensor([-1.0], requires_grad=True)
        result = net.act(value)
        result.sum().backward()
        assert result.item() <= 0
        assert (value.grad.item() == 0) == (net.activation_name == "relu")


def test_fuzzy_deferral_forks_preserve_parent_and_exact_veto_counts():
    if not DEFAULT_REFERENCE.exists():
        pytest.skip("Pinned Continual Backprop checkout unavailable")
    rng = torch.Generator().manual_seed(7)
    model = SmallCNN(channels=[4], fc_dims=[4], image_size=8, kernel_size=3, out_features=3,
                     activation="gelu", generator=rng)
    optimizer = native_adam(model, 0.0003)
    plan = dict(recovery_boost=2.0, recovery_steps=100, followup_updates=2, windows=[[1, 1]],
                benchmark=dict(late_hard_tasks_zero_based=[0]))
    recycler = recycler_for("full", model, 531, plan, None)
    data = torch.rand(6, 8, 8, 3, generator=rng)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    batches = torch.arange(6).reshape(3, 2)
    xb = data[batches[0]].permute(0, 3, 1, 2)
    logits, _, posts = model.forward_with_activations(xb)
    recycler.observe_activations(posts)
    loss = torch.nn.functional.cross_entropy(logits, labels[batches[0]])
    loss.backward()
    recycler.observe_threshold_gradients(model, 1, 0)
    optimizer.step()
    for ages, base in zip(recycler._snr_ages, recycler._snr_thresholds, strict=True):
        ages[:] = [910, 910, 0, 0]
        base[:] = 1000
    recycler.threshold_monitor.decisions = [fuzzy_snr_thresholds(
        age, base, [0, 1, 0, 0], [1, 1, 1, 1], [True] * 4, mode="fuzzy_early",
    ) for age, base in zip(recycler._snr_ages, recycler._snr_thresholds, strict=True)]
    recycler._snr_pending = [decision["selected"].copy() for decision in recycler.threshold_monitor.decisions]
    before_model = [p.detach().clone() for p in model.parameters()]
    before_opt = copy.deepcopy(optimizer.state_dict())
    before_rng = recycler._weight_gen.get_state()
    probe = DeferralProbe(plan, 531)
    probe.begin_task(0, batches, data, labels, xb, labels[batches[0]], "batch", "heldout")
    probe.observe(1, 1, model, optimizer, recycler, xb)
    probe.observe(1, 1, model, optimizer, recycler, xb)
    assert len(probe.events) == 1
    event = probe.events[0]
    assert event["eligible"] == [[0, 1], [0, 1]]
    assert event["fuzzy_reset"] == [[0], [0]]
    assert event["random_reset"] == [random_reset_ids([0, 1], [0], 531, 1, i) for i in range(2)]
    assert all(len(ids) == 1 for ids in event["random_reset"])
    assert torch.equal(before_rng, recycler._weight_gen.get_state())
    assert all(torch.equal(old, p) for old, p in zip(before_model, model.parameters(), strict=True))
    for key, state in optimizer.state_dict()["state"].items():
        assert all(torch.equal(before_opt["state"][key][name], item) for name, item in state.items())


def test_warmup_and_variable_batch_sizes_with_two_adjacent_resets():
    net = SmallCNN(channels=[2],fc_dims=[3],image_size=8)
    cfg = RecyclerConfig(kind="snr_fuzzy_recovery",snr_tau_max=1000,
        recovery_steps=100,recovery_boost=2,zero_outgoing_after_event=True,
        fuzzy_threshold=dict(mode="fuzzy_early",allow_convolutional=True))
    r = Recycler(cfg,seed=51)
    r.initialize_learning_monitor(net)
    opt = torch.optim.SGD(net.parameters(),lr=.01,momentum=.9)
    for param in net.parameters():
        param.grad = torch.zeros_like(param)
    for step,bs in enumerate([256,256,256,128,4],1):
        r.observe_activations([torch.zeros(bs,2,2,2),torch.zeros(bs,3)])
        r.observe_threshold_gradients(net,step,0)
        decision = r.threshold_monitor.decisions[0]
        assert decision["ready"].all() == (step>=5)
        assert r.due(step) == (step>=5)
    assert np.all(r._snr_ages[0]==900)
    opt.step()
    x = torch.zeros(4,3,8,8)
    event = r.run_event(net,opt,score_x=x,probe_x=x,step=5,task_idx=0)
    assert event.total_recycled==5
    assert torch.count_nonzero(net.outgoing_linear(0).weight)==0
    assert torch.count_nonzero(net.outgoing_linear(1).weight)==0
    assert all(not np.any(x) for x in r._snr_ages)
    assert all(not np.any(layer["count"]) for layer in r.threshold_monitor.layers)
    for param in net.parameters():
        param.grad = torch.ones_like(param)
    r.apply_recovery_gradient_boost(net,105)
    assert torch.all(net.outgoing_linear(0).weight.grad==2)
    r.apply_recovery_gradient_boost(net,106)
    assert torch.all(net.outgoing_linear(0).weight.grad==2)


def test_cbp_matches_unmodified_gnt_on_identical_updates():
    GnT = pytest.importorskip("lop.algos.gnt").GnT
    from src.continual_backprop import ContinualBackprop
    a = MLP(4,[8,6],3)
    b = copy.deepcopy(a)
    a_opt = torch.optim.SGD(a.parameters(),lr=.01,momentum=.9)
    b_opt = torch.optim.SGD(b.parameters(),lr=.01,momentum=.9)
    port = ContinualBackprop(a,a_opt,{"maturity":2,"rate":.125})
    reference = GnT([b.linears[0],b.act,b.linears[1],b.act,b.linears[2]],
        "relu",b_opt,decay_rate=.99,maturity_threshold=2,replacement_rate=.125,
        util_type="adaptable_contribution",accumulate=True)
    total = 0
    for step in range(12):
        x = torch.randn(5,4)
        posts = []
        for model,opt in ((a,a_opt),(b,b_opt)):
            opt.zero_grad(set_to_none=True)
            out,_,features = model.forward_with_activations(x)
            out.square().mean().backward()
            opt.step()
            posts.append(features)
        state = torch.get_rng_state()
        selected = port.step(posts[0])
        total += sum(idx.numel() for idx in selected)
        torch.set_rng_state(state)
        reference.gen_and_test([p.detach() for p in posts[1]])
        for p,q in zip(a.parameters(),b.parameters()):
            assert torch.equal(p,q)
        if step==1:
            assert total==0
    assert total>0
    for age,actual in zip(reference.ages,port.gnt.ages):
        assert torch.equal(age,actual)


def test_replay_detects_changed_schedule(tmp_path):
    import hashlib

    path = tmp_path / "events.json"
    payload = b'{"widths":[2],"events":[[8,[1]]],"total_resets":1}'
    path.write_bytes(payload)
    config = RecyclerConfig(kind="snr_dose_yoked", yoked_schedule_path=str(path),
        replay_selection="random", schedule_sha256=hashlib.sha256(payload).hexdigest())
    recycler = Recycler(config, seed=3)
    recycler.load_snr_dose_yoked_schedule(path, [2])
    assert recycler.due(8)
    path.write_bytes(payload.replace(b"8", b"9"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        recycler.load_snr_dose_yoked_schedule(path, [2])
