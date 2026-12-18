"""Validate the four tie-history cells and estimate paired, seed-level effects."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts import revision_fashion_tie_history as trial
from scripts.revision_fashion_checkpoint_audit import assessment
from scripts.revision_fashion_random_ties_audit import ENDPOINTS, reconstruct
from scripts.revision_replay_confirm import paired_effect

PRIMARY = "current_after_I"
CELLS = ("II", "IR", "RI", "RR")
DIFF = "periodic_minus_donor"


def contrasts(cells):
    """First letter is inherited history, second is the current-task intervention."""
    ii, ir, ri, rr = (cells[k] for k in CELLS)
    return dict(current_after_I=ir-ii, current_after_R=rr-ri,
                history_with_I=ri-ii, history_with_R=rr-ir,
                interaction=(rr-ri)-(ir-ii), total=rr-ii)


def check_record(record, n, has_reset):
    _, post, pre, loss, grad = record
    if (any(type(x) is not int or x < 0 or x > n for x in (post,pre))
            or not np.isfinite([loss,grad]).all() or grad <= 0 or (not has_reset and post!=pre)):
        raise ValueError(f"Bad measurement {record}")


def measures(rows, plan):
    b = plan["benchmark"]
    steps = b["eval_steps"]
    out = {}
    for j,key in enumerate(("post","pre"),1):
        a = np.array([[r[j] for r in task["records"]] for task in rows],dtype=int)
        if a.shape != (len(b["late_hard_tasks_zero_based"]),len(steps)):
            raise ValueError("Missing task readings")
        means = a.mean(axis=0)*100/plan["test_size"]
        out.update({f"{key}_{step}":float(x) for step,x in zip(steps,means)})
        out[key+"_early"] = float(means[:-1].mean())
    if out["post_"+str(steps[-1])]<b["gate_min_final_within_task_accuracy_pct"]:
        raise ValueError("Failed inherited final accuracy criterion")
    return out


def check_run(root, seed, name, history, plan, digest, manifest, grid, reference):
    path = root/f"s{seed}"/f"{name}_{history}.json"
    saved = json.loads(path.read_bytes())
    original = trial.original(seed,name,history)
    old = json.loads(original.read_bytes())
    expected = dict(seed=seed,schedule=name,history=history,torch_version=old["torch_version"],
                    trainer_sha256=trial.sha(Path(trial.__file__)),plan_sha256=digest,
                    parent_sha256=trial.sha(original),manifest_sha256=trial.sha(manifest))
    if (saved["identity"]!=expected or saved["n_events"]!=len(grid["events"])
            or saved["scores_sha256"]!=trial.sha(path.with_suffix(".npz"))):
        raise ValueError(f"Identity mismatch at {path}")
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
        scores={key:data[key] for key in ("parent","switched")}
    tasks=saved["tasks"]
    b=plan["benchmark"]
    steps=b["eval_steps"]
    size=b["updates_per_task"]
    late=b["late_hard_tasks_zero_based"]
    widths=plan["widths"]
    if [row["task"] for row in tasks]!=[k+1 for k in late]:
        raise ValueError("Incorrect task order")
    events=grid["events"]
    n=sum(t<=late[0]*size for t,_ in events)
    start=n
    rng=np.random.default_rng([seed,0x5EED3])
    for _ in range(start):
        for width in widths:
            rng.permutation(width)
    for arr in scores.values():
        if (arr.shape!=(len(events)-start,len(widths),widths[0]) or arr.dtype!=np.float64
                or not np.isfinite(arr).all() or (arr<0).any()):
            raise ValueError("Invalid recorded scores")
    pre={row["t"]:row["before"] for row in old["probes"]}
    count=0
    branches={"parent":history,"switched":trial.OTHER[history]}
    cells={history+c:[] for c in branches.values()}
    for task,row in zip(late,tasks,strict=True):
        if (row["event_start"]!=n or len(row["entry_sha256"])!=64 or
                len(row["parent"]["events"])!=len(row["switched"]["events"])):
            raise ValueError("Task entry or branch size mismatch")
        times=set()
        diverged=False
        for ei,control in enumerate(row["parent"]["events"]):
            t,quota=events[n]
            if ((t-1)//size!=task or control!=old["reset_events"][n]
                    or control[0]!=t or row["switched"]["events"][ei][0]!=t):
                raise ValueError("Event differs from parent task or schedule")
            times.add(t)
            q=n-start
            if not diverged and not np.array_equal(scores["parent"][q],scores["switched"][q]):
                raise ValueError("Scores diverged before choices changed")
            for layer,(k,width) in enumerate(zip(quota,widths,strict=True)):
                order=rng.permutation(width)
                count+=k
                for branch,policy in branches.items():
                    ids=row[branch]["events"][ei][1][layer]
                    if len(ids)!=k:
                        raise ValueError("Quota changed")
                    if k:
                        random_ids,index_ids,_=reconstruct(scores[branch][q,layer],k,order)
                        if ids!=(random_ids if policy=="R" else index_ids):
                            raise ValueError(f"Wrong selection {path} {branch} {t} {layer}")
            diverged |= control!=row["switched"]["events"][ei]
            n+=1
        for branch,policy in branches.items():
            body=row[branch]
            if [r[0] for r in body["records"]]!=steps:
                raise ValueError("Unexpected checkpoint grid")
            cells[history+policy].append(body)
            for j,record in enumerate(body["records"]):
                t=task*size+record[0]
                check_record(record,plan["test_size"],t in times)
                r=old["records"][task*len(steps)+j]
                if row["hashes"]!=[r[k] for k in ("batch_sha256","validation_sha256","permutation_sha256")]:
                    raise ValueError("Mismatched training or evaluation stream")
                if branch=="parent":
                    correct=round(r["val_accuracy"]*plan["test_size"])
                    if record!=[r["step"],correct,pre.get(t,correct),r["val_loss"],r["output_grad_norm"]]:
                        raise ValueError("Failed to duplicate original checkpoint")
    if n!=len(events):
        raise ValueError("Missing events")
    estimates={k:measures(v,plan) for k,v in cells.items()}
    comparator=reference["arms"][name+"_"+trial.SELECTOR[history]]
    for key in ENDPOINTS:
        if abs(estimates[history*2][key]-comparator[key])>1e-10:
            raise ValueError("Inconsistent original estimates")
    return estimates, count, n-start, [t["hashes"] for t in tasks]


def check_seed(root,seed,plan,digest,reference):
    if reference["seed"]!=seed:
        raise ValueError("Wrong reference order")
    _,_,grids=trial.previous.study.schedules(trial.previous.study.ROOT,seed,plan)
    arms={}
    units, hashes=None,None
    events={}
    for name in plan["schedules"]:
        grid, manifest=grids[name]
        arms[name]={}
        for h in plan["histories"]:
            result,count,n,streams=check_run(root,seed,name,h,plan,digest,manifest,grid,reference)
            if units is not None and (count!=units or hashes!=streams):
                raise ValueError("Counts or training streams differ")
            units,hashes=count,streams
            events[name]=n
            arms[name].update(result)
    return dict(seed=seed,units_per_cell=units,events=events,arms=arms)


def summarize(x,confidence):
    return paired_effect(x,confidence) | dict(positive=int((x>1e-10).sum()),
            negative=int((x< -1e-10).sum()),seed_values=x.tolist())


def analyze(rows,plan,prior):
    if [r["seed"] for r in rows]!=list(range(611,659)):
        raise ValueError("Require the complete 48-stream cohort")
    outcomes={}
    for key in ENDPOINTS:
        vectors={}
        for name in plan["schedules"]:
            cells={k:np.array([r["arms"][name][k][key] for r in rows]) for k in CELLS}
            vectors[name]=cells|contrasts(cells)
        vectors[DIFF]={k:vectors["periodic"][k]-v for k,v in vectors["fuzzy"].items()}
        np.testing.assert_allclose(vectors[DIFF]["total"],
            prior["outcomes"][key]["change"]["fuzzy_minus_periodic"]["seed_values"],atol=1e-10,rtol=0)
        outcomes[key]={}
        for name,values in vectors.items():
            for a,b in (("current_after_I","history_with_R"),("history_with_I","current_after_R")):
                np.testing.assert_allclose(values[a]+values[b],values["total"],atol=1e-10,rtol=0)
            outcomes[key][name]={k:summarize(x,plan["confidence"]) for k,x in values.items()}
    p=outcomes["post_early"][DIFF][PRIMARY]
    return dict(plan_sha256=trial.sha(trial.PLAN),analysis_sha256=trial.sha(Path(__file__)),
                trainer_sha256=trial.sha(Path(trial.__file__)),n_seeds=len(rows),
                primary="post_early."+DIFF+"."+PRIMARY,decision=assessment(p,plan["margin_pp"]),
                excludes_zero=p["lower_pp"]>0 or p["upper_pp"]<0,
                late_units_per_cell=sum(r["units_per_cell"] for r in rows),seed_results=rows,outcomes=outcomes)


def run(root,verify_seed=None):
    plan,digest=trial.design()
    prior=json.loads((trial.previous.ROOT/"audit.json").read_bytes())
    if verify_seed is not None:
        ref=next(r for r in prior["seed_results"] if r["seed"]==verify_seed)
        check_seed(root,verify_seed,plan,digest,ref)
        print(f"Verified both schedules and all four cells for {verify_seed}")
        return
    rows=[check_seed(root,s,plan,digest,r) for s,r in
          zip(plan["evaluation_seeds"],prior["seed_results"],strict=True)]
    result=analyze(rows,plan,prior)
    trial.write_json(root/"audit.json",result)
    with (root/"seed_metrics.csv").open("w",newline="") as out:
        w=csv.writer(out)
        w.writerow(["seed","schedule","history","current",*ENDPOINTS])
        for r in rows:
            for name,cells in r["arms"].items():
                for (h,c),values in cells.items():
                    w.writerow([r["seed"],name,h,c,*[values[k] for k in ENDPOINTS]])
    with (root/"paired_effects.csv").open("w",newline="") as out:
        w=csv.writer(out)
        cols=["n_seeds","mean_pp","lower_pp","upper_pp","positive","negative"]
        w.writerow(["endpoint","schedule","quantity",*cols])
        for key,data in result["outcomes"].items():
            for name,est in data.items():
                for label,z in est.items():
                    w.writerow([key,name,label,*[z[k] for k in cols]])
    print(result["primary"],result["decision"],result["excludes_zero"])
    for name,est in result["outcomes"]["post_early"].items():
        for label,z in est.items():
            print(name,label,*(round(z[k],4) for k in ("mean_pp","lower_pp","upper_pp")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=trial.ROOT)
    parser.add_argument("--verify-seed",type=int)
    args=parser.parse_args()
    run(args.root,args.verify_seed)
