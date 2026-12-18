"""Branch at each late task to vary current SNR ties independently of training history."""
import argparse
import copy
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts import revision_fashion_random_ties as previous
from scripts.revision_fashion_checkpoint import parent, recycler_for, score, sha
from scripts.revision_cifar_replay import write_json
from scripts.revision_cifar_schedule import artifacts
from src.config import set_determinism
from src.data import _SALT_PERMUTATION, _SALT_STREAM
from src.models import MLP
from src.train import _SALT_MODEL_INIT

PLAN = Path("configs/revision/fashion_tie_history.json")
ROOT = Path("runs/revision/fashion-tie-history")
SELECTOR = {"I": "snr", "R": "snr_random_ties"}
OTHER = {"I": "R", "R": "I"}


def design():
    extra = json.loads(PLAN.read_bytes())
    plan, old = previous.design()
    if old != extra["ties_plan_sha256"] or sha(previous.ROOT / "audit.json") != extra["ties_audit_sha256"]:
        raise ValueError("Parent tie experiment changed")
    return plan | extra, sha(PLAN)


def original(seed, schedule, history):
    return (artifacts(previous.study.ROOT, seed, schedule+"_snr") if history == "I"
            else artifacts(previous.ROOT, seed, schedule))


def clone_switch(state, history, lottery):
    """Clone the entire coupled model/optimizer object graph. The original is never reloaded."""
    model, optimizer, recycler = copy.deepcopy(state)
    recycler.cfg = replace(recycler.cfg, replay_selection=SELECTOR[OTHER[history]])
    if history == "I":
        if recycler._tie_rng is not None:
            raise ValueError("Unexpected lottery for index history")
        recycler._tie_rng = copy.deepcopy(lottery)
    else:
        if recycler._tie_rng.bit_generator.state != lottery.bit_generator.state:
            raise ValueError("Lottery not aligned with event number")
        recycler._tie_rng = None
    return model, optimizer, recycler


def state_digest(state):
    """Fingerprint all task-entry training state apart from the intervention-specific tie RNG."""
    model, optimizer, recycler = state
    h = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if isinstance(x, np.ndarray):
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=str):
                add(key)
                add(x[key])
        elif isinstance(x, (list, tuple)):
            for item in x:
                add(item)
        else:
            h.update(repr(x).encode())
        h.update(b"|")
    add(model.state_dict())
    add(optimizer.state_dict())
    rec = recycler.state_dict()
    rec.pop("tie_rng", None)
    add(rec)
    return h.hexdigest()


def train_task(state, task, batches, test, bench, late):
    model, optimizer, recycler = state
    records, events, scores = [], [], []
    for step, (xb, yb) in enumerate(batches, 1):
        t = task * bench["updates_per_task"] + step
        optimizer.zero_grad(set_to_none=True)
        logits, _, posts = model.forward_with_activations(xb)
        recycler.observe_activations(posts)
        F.cross_entropy(logits, yb).backward()
        recycler.observe_threshold_gradients(model, t, task)
        recycler.apply_recovery_gradient_boost(model, t)
        optimizer.step()
        due = recycler.due(t)
        measure = step in bench["eval_steps"]
        before = score(model, *test)[0] if late and measure and due else None
        if due:
            if late:
                scores.append(np.stack([a/b for a,b in zip(recycler._snr_ages, recycler._snr_thresholds, strict=True)]))
            event = recycler.run_event(model, optimizer, xb, xb, t, task)
            events.append([t, [event.recycled[i].tolist() for i in range(len(model.hidden_dims))]])
        if measure:
            correct, loss = score(model, *test)
            grad = model.linears[-1].weight.grad.norm().item()
            if not np.isfinite([loss, grad]).all() or grad <= 0:
                raise ValueError(f"Unhealthy score at {t}")
            records.append([step, correct, correct if before is None else before, loss, grad])
    recycler.end_task(task)
    return dict(records=records, events=events), scores


def worker(seed, schedule, history, root=ROOT):
    plan, digest = design()
    if seed not in plan["evaluation_seeds"] or torch.get_num_threads() != 1:
        raise ValueError("Require one CPU thread and a study B seed")
    set_determinism(seed)
    directory = root / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{schedule}_{history}.json"
    lock = path.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    donor, samples, grids = previous.study.schedules(previous.study.ROOT, seed, plan)
    grid, manifest = grids[schedule]
    ref = original(seed, schedule, history)
    arm = "replay_"+SELECTOR[history]
    old = plan["b2_plan_sha256"] if history == "I" else plan["ties_plan_sha256"]
    parent.verify_arm(ref, seed, arm, donor, samples, grid, manifest, plan, old)
    diag = json.loads(ref.read_bytes())
    if diag["torch_version"] != torch.__version__:
        raise ValueError("Runtime differs from previous training")
    identity = dict(seed=seed, schedule=schedule, history=history, torch_version=str(torch.__version__),
                    trainer_sha256=sha(Path(__file__)), plan_sha256=digest, parent_sha256=sha(ref),
                    manifest_sha256=sha(manifest))
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["identity"] != identity or saved["scores_sha256"] != sha(path.with_suffix(".npz")):
            raise ValueError(f"Existing job mismatch {path}")
        return
    print("START", path.stem, seed, flush=True)
    started = time.monotonic()
    (x,y),(tx,ty),train_ids,heldout_ids = parent.dataset(previous.SOURCE, plan, "test")
    b = plan["benchmark"]
    perm_rng = np.random.default_rng([seed, _SALT_PERMUTATION])
    permutations = [torch.from_numpy(perm_rng.permutation(x.shape[1])) for _ in range(b["tasks"])]
    model = MLP(hidden_dims=plan["widths"], activation="gelu",
                generator=torch.Generator().manual_seed(seed ^ _SALT_MODEL_INIT))
    opt = torch.optim.SGD(model.parameters(), lr=b["learning_rate"], momentum=b["momentum"])
    rec = recycler_for(arm, model, seed, plan, None, manifest)
    state = model, opt, rec
    lottery = np.random.default_rng([seed, 0x5EED3])
    start, n, elapsed = 0, 0, 0.
    ck = path.with_suffix(".pt")
    if ck.exists():
        saved = torch.load(ck, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError(f"Invalid checkpoint {ck}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        rec.load_state_dict(saved["recycler"])
        start, n, elapsed = saved["start"], saved["n"], saved["elapsed"]
        lottery.bit_generator.state = saved["lottery"]
    probes = {p["t"]:p["before"] for p in diag["probes"]}
    tasks, diag_scores, switch_scores = [], [], []
    for task in range(start,b["tasks"]):
        late = task in b["late_hard_tasks_zero_based"]
        order = np.random.default_rng([seed, _SALT_STREAM, task]).permutation(len(x))
        perm = permutations[task]
        xb = x[torch.from_numpy(order)[:, None], perm[None, :]]
        yb = y[torch.from_numpy(order)]
        batches = list(zip(xb.split(b["batch_size"]), yb.split(b["batch_size"]), strict=True))
        test = tx[:,perm],ty
        hashes = [parent.digest_array(z) for z in (train_ids[order],heldout_ids,perm)]
        if late:
            entry = state_digest(state)
            switched = clone_switch(state, history, lottery)
            if state_digest(switched) != entry:
                raise ValueError("Clone not identical at task entry")
            changed, scores = train_task(switched, task, batches, test, b, late)
            switch_scores.extend(scores)
            if state_digest(state) != entry:
                raise ValueError("Switched branch modified the parent")
        control, scores = train_task(state, task, batches, test, b, late)
        diag_scores.extend(scores)
        end = n+len(control["events"])
        if control["events"] != diag["reset_events"][n:end] or rec.event_idx != end:
            raise ValueError(f"Original selections differ at {seed} {schedule} {history} {task}")
        for _ in range(n, end):
            for width in plan["widths"]:
                lottery.permutation(width)
        for j,(step,correct,before,loss,grad) in enumerate(control["records"]):
            t = task*b["updates_per_task"]+step
            r = diag["records"][task*len(b["eval_steps"])+j]
            expected_hashes = [r[k] for k in ("batch_sha256","validation_sha256","permutation_sha256")]
            if (r["task"] != task or r["step"] != step or hashes != expected_hashes or
                    correct/len(ty) != r["val_accuracy"] or before != probes.get(t,correct) or
                    loss != r["val_loss"] or grad != r["output_grad_norm"]):
                raise ValueError(f"Parent record mismatch at {seed} {schedule} {history} {t}")
        if late:
            for a,c in zip(changed["events"],control["events"],strict=True):
                if a[0]!=c[0] or list(map(len,a[1]))!=list(map(len,c[1])):
                    raise ValueError("Branch event quota mismatch")
            random_rec = switched[2] if history=="I" else rec
            if (lottery.bit_generator.state != random_rec._tie_rng.bit_generator.state or
                    not torch.equal(switched[2]._weight_gen.get_state(), rec._weight_gen.get_state())):
                raise ValueError("Replacement or permutation stream mismatch")
            tasks.append(dict(task=task+1, entry_sha256=entry, hashes=hashes, event_start=n,
                              parent=control, switched=changed))
        n = end
        if (task+1)%20==0 and not late:
            tmp=ck.with_suffix(".pt.tmp")
            torch.save(dict(identity=identity,start=task+1,n=n,elapsed=elapsed+time.monotonic()-started,
                            model=model.state_dict(),optimizer=opt.state_dict(),recycler=rec.state_dict(),
                            lottery=lottery.bit_generator.state),tmp)
            tmp.replace(ck)
            print("PROGRESS", seed, path.stem, task+1, round(time.monotonic()-started,1), flush=True)
    if n!=len(grid["events"]) or len(tasks)!=20:
        raise ValueError("Incomplete trajectory")
    packed = path.with_suffix(".npz")
    np.savez_compressed(packed,parent=np.array(diag_scores),switched=np.array(switch_scores))
    write_json(path,dict(identity=identity,tasks=tasks,scores_sha256=sha(packed),n_events=n,
                         seconds=elapsed+time.monotonic()-started))
    ck.unlink(missing_ok=True)
    print("DONE", seed, path.stem, round(time.monotonic()-started,1), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",type=int)
    parser.add_argument("schedule",choices=("periodic","fuzzy"))
    parser.add_argument("history",choices=tuple(SELECTOR))
    args=parser.parse_args()
    worker(args.seed,args.schedule,args.history)
