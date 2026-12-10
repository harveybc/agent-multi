"""Two-cut publication witness in a private fixture directory, never a live publisher."""
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from tools.role633_strict import key,read,PINS,checked,ROLES
from tools.role621_plateau import Plateau
from tools.role624_fixture import Ref
from tools.role620_h4_manifest import ROOT
from tools.role620_h4_manifest import file_sha,digest
import numpy as np

ARMS=("F","W","C")
SCOPE="NON_GOVERNING_D3_FIXTURE_ONLY"
WEEKS=("2024-12-02","2024-12-09","2024-12-16")


def publish(path,record):
    """Make a whole record visible at once, refusing retries with different content."""
    raw=(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(raw);tmp.flush();os.fsync(tmp.fileno())
    try:
        try: os.link(tmp.name,path)
        except FileExistsError:
            if path.read_bytes()!=raw: raise ValueError("conflicting cut")
    finally: Path(tmp.name).unlink()


def cut(folder,dates,idx,candidate,champions,qualified):
    if idx not in (0,1) or len(dates)!=2 or set(champions)!=set(ARMS): raise ValueError("invalid fold")
    previous=None if idx==0 else read(folder/"cut-1.json")
    if previous is not None and (previous["cutoff"]!=dates[0] or previous["scope"]!=SCOPE):
        raise ValueError("invalid predecessor")
    parents=dict.fromkeys(ARMS) if previous is None else previous["active"]
    active=parents.copy(); events={}
    if idx==0 and len(set(champions.values()))!=1: raise ValueError("inconsistent common start")
    for arm in ARMS:
        if arm=="F" and idx:
            events[arm]="fixed" if parents[arm] else "unavailable"
            continue
        if not qualified or champions[arm] is None:
            events[arm]="retain" if parents[arm] else "unavailable"
            continue
        pkg=candidate(arm)
        if pkg["scope"]!=SCOPE or pkg["champion"]!=champions[arm] or pkg["cutoff"]!=dates[idx]:
            raise ValueError("wrong package")
        active[arm]=key(pkg);events[arm]="published_in_fixture"
    if idx==0 and len(set(active.values()))!=1: raise ValueError("unequal common start")
    record=dict(scope=SCOPE,cutoff=dates[idx],parents=parents,active=active,events=events,
                predecessor=key(previous) if previous is not None else None)
    publish(folder/f"cut-{idx+1}.json",record)
    return record


def no_champion():
    gate=Plateau();models,opts=([Ref() for _ in ROLES] for _ in range(2))
    for i in range(1,41): event=gate.observe(models,opts,i,100.,0.)
    if event!="no_eligible_champion" or gate.anchor is not None: raise ValueError("inactivity accepted")
    return gate.anchor_epoch


def prepare(dest,base,old):
    from tools.role633_fold import probe
    ref=read(ROOT/"docs/work_plan/634_strict_account_selector/RESULT.json")
    folds=probe(base/"data/folds.csv")
    dates=[r["cutoff"] for r in folds["rows"] if r["years"]==4]
    def forbidden(_): raise AssertionError("refit or publish attempted without champion")
    none=dict.fromkeys(ARMS,no_champion())
    for y in (4,8):
        folder=dest/f"h{y}";folder.mkdir()
        book=ref["books"][str(y)]["strict"];checks=ref["checks"][str(y)]
        if key(book)!=checks["strict_replay_seal"] or checks["real_epoch_one"]["champion"]!=1:
            raise ValueError("unsealed witness")
        roles={}
        for r in ROLES:
            q=book["quartet"][r];src=old/f"{r}-{y}.npz"
            checked(src,q["projection"])
            with np.load(src) as z: means=digest(z["means"])
            roles[r]=dict(**q,means=means)
        package=dict(scope=SCOPE,years=y,cutoff=dates[0],seed=7,champion=1,roles=roles,
                risk=file_sha(base/"data/RISK.json"),config=PINS["MODEL_CONFIG.json"],
                source_recipe=PINS["RECIPE.json"],scaler=PINS["scaler-manifest.json"],
                support=PINS["SUPPORT.json"],calendar=PINS["folds.csv"],selector_seal=key(book),
                controller={n:file_sha(ROOT/n) for n in ("tools/role621_epoch.py","tools/role404_fit.py",
                       "tools/role404_account.py","app/horizon_risk_rules.py","app/three_signal_learning.py")})
        publish(folder/"package.json",package)
        # Positive sandbox fixture, not a B0 approval or a fit on the operational window.
        start=cut(folder,dates,0,lambda _:package,dict.fromkeys(ARMS,1),True)
        resumed=cut(folder,dates,1,forbidden,none,True)
        if start["active"]!=resumed["active"]: raise AssertionError("package replaced")
        cold=folder/"cold";cold.mkdir()
        for idx in (0,1):
            result=cut(cold,dates,idx,forbidden,none,False)
            if any(result["active"].values()): raise AssertionError("cold publication")


if __name__=="__main__": prepare(*map(Path,sys.argv[1:]))
