"""Verify the local mirror before producing the operator report."""
import hashlib
import json
from pathlib import Path
import sys


def report(root):
    res=json.loads((root/"RESULT.json").read_text())
    assert {(r["seed"],r["arm"]) for r in res["scores"]}=={
        (s,a) for s in (7,31) for a in ("original","extended","updates")}
    lines=["# 568. Paired history comparison","",f"Decision: {res['decision']}","",
           "| Seed | Arm | Epochs | Best epoch | Monitor MAE | BUY bp | SELL bp |",
           "|---:|---|---:|---:|---:|---:|---:|"]
    for row in res["scores"]:
        d=root/f"{row['seed']}-{row['arm']}"
        receipt=json.loads((d/"done.json").read_text())
        for filename in ("pred.csv","epochs.csv","curves.png","champion.pt"):
            assert hashlib.sha256((d/filename).read_bytes()).hexdigest()==receipt["files"][filename]
        lines.append("| {seed} | {arm} | {epochs} | {champ} | {mae:.7f} | {buy_bp:.5f} | {sell_bp:.5f} |".format(**row))
    lines.extend(["","Extended minus reference (normalized MAE, paired weekly 95% interval):",""])
    for c in res["comparisons"]:
        lines.append("- {reference}: {mean:+.7f} [{lo:+.7f}, {hi:+.7f}]".format(**c))
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report(Path(sys.argv[1]))
