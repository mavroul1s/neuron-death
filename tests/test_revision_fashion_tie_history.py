"""Small deterministic branch tests, including nonempty optimizer and recovery state."""
import copy
import numpy as np
import pytest
import torch

from scripts import revision_fashion_tie_history as trial
from scripts.revision_cifar_replay import write_json


@pytest.mark.parametrize("history", ["I", "R"])
def test_branch_inherits_state_and_leaves_history_intact(history, tmp_path):
    seed = 625
    b = dict(updates_per_task=6, eval_steps=[1, 2, 4, 6])
    plan = dict(benchmark=b, recovery_boost=2, recovery_steps=10)
    path = tmp_path / "manifest.json"
    grid = dict(total_resets=30, widths=[12, 12], events=[[i, [2, 0] if i%2 else [0, 3]] for i in range(1,13)])
    write_json(path, grid)
    g = torch.Generator().manual_seed(seed)
    model = trial.MLP(hidden_dims=grid["widths"],activation="gelu",generator=g)
    opt = torch.optim.SGD(model.parameters(),lr=.03,momentum=.9)
    rec = trial.recycler_for("replay_"+trial.SELECTOR[history],model,seed,plan,None,path)
    state = model,opt,rec
    batches = [(torch.rand(8,784,generator=g),torch.arange(8)) for _ in range(6)]
    test = torch.rand(12,784,generator=g), torch.arange(12)%10
    trial.train_task(state,0,batches,test,b,False)
    rng = np.random.default_rng([seed,0x5EED3])
    for _ in range(12):
        rng.permutation(12)
    start = trial.state_digest(state)
    changed = trial.clone_switch(state, history, rng)
    assert start == trial.state_digest(changed)
    assert changed[1].param_groups[0]["params"][0] is next(changed[0].parameters())
    assert len(changed[1].state) and changed[2]._snr_hist and changed[2].event_idx==6
    identical = copy.deepcopy(state)
    switch, left = trial.train_task(changed,1,batches,test,b,True)
    assert start == trial.state_digest(state)
    parent, right = trial.train_task(state,1,batches,test,b,True)
    assert parent==trial.train_task(identical,1,batches,test,b,True)[0]
    assert trial.state_digest(state)==trial.state_digest(identical)
    assert torch.equal(rec._weight_gen.get_state(),changed[2]._weight_gen.get_state())
    assert np.array_equal(left[0],right[0])
    assert parent["events"] != switch["events"]
    for i, (fixed,random) in enumerate(zip(parent["events"],switch["events"],strict=True)):
        if history=="R":
            fixed,random=random,fixed
        for layer in range(2):
            order=rng.permutation(12)
            k=grid["events"][i+6][1][layer]
            s=(right if history=="I" else left)[i][layer]
            t=(left if history=="I" else right)[i][layer]
            assert fixed[1][layer]==sorted(np.argsort(-s,kind="stable")[:k])
            assert random[1][layer]==sorted(order[np.argsort(-t[order],kind="stable")[:k]])
    if history=="R":
        with pytest.raises(ValueError,match="not aligned"):
            trial.clone_switch(state,history,np.random.default_rng(42))


def test_primary_and_both_decompositions():
    from scripts import revision_fashion_tie_history_audit as audit
    cells = {"II":1., "IR":4., "RI":8., "RR":16.}
    effects = audit.contrasts(cells)
    assert effects[audit.PRIMARY]==3
    assert effects == dict(current_after_I=3,current_after_R=8,history_with_I=7,
                           history_with_R=12,interaction=5,total=15)
    assert effects["current_after_I"]+effects["history_with_R"]==effects["total"]
    assert effects["current_after_R"]+effects["history_with_I"]==effects["total"]


def test_pre_post_validation_and_equal_step_weights():
    from scripts import revision_fashion_tie_history_audit as audit
    with pytest.raises(ValueError):
        audit.check_record([1,60,61,.2,.1],100,False)
    with pytest.raises(ValueError):
        audit.check_record([1,60,61,.2,0.],100,True)
    with pytest.raises(ValueError):
        audit.check_record([1,60,61,float("nan"),.1],100,True)
    plan=dict(test_size=100,benchmark=dict(eval_steps=[1,3,7,10],late_hard_tasks_zero_based=[99],
             gate_min_final_within_task_accuracy_pct=40))
    records = [[k,v,v+2,.1,.1] for k,v in zip([1,3,7,10],[30,40,50,80])]
    x=audit.measures([{"records":records}],plan)
    assert x["post_early"]==40 and x["pre_early"]==42 and x["post_10"]==80
    records[-1][1]=39
    with pytest.raises(ValueError,match="final accuracy"):
        audit.measures([{"records":records}],plan)


def test_paired_contrast_intervals_and_donor_sign():
    from scripts import revision_fashion_tie_history_audit as audit
    p={"schedules":["fuzzy","periodic"],"margin_pp":.5,"confidence":.95}
    def values(x):
        return {k:x for k in audit.ENDPOINTS}
    cells=lambda xs: {k:values(x) for k,x in zip(audit.CELLS,xs)}
    data=[dict(seed=i,units_per_cell=10,arms={"fuzzy":cells([63,64,65,66]),
            "periodic":cells([60,61+(i%2)*.1,62,64])}) for i in range(611,659)]
    old={"outcomes":{k:{"change":{"fuzzy_minus_periodic":{"seed_values":[1.]*48}}}
                     for k in audit.ENDPOINTS}}
    result=audit.analyze(data,p,old)
    assert result["decision"]=="practically_small"
    assert result["outcomes"]["post_early"][audit.DIFF][audit.PRIMARY]["mean_pp"]==pytest.approx(.05)
    with pytest.raises(ValueError,match="complete"):
        audit.analyze(data[:-1],p,old)
    old["outcomes"]["post_early"]["change"]["fuzzy_minus_periodic"]["seed_values"][0]=2.
    with pytest.raises(AssertionError):
        audit.analyze(data,p,old)
