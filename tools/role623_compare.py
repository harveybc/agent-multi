"""Compare completed independent launches; timing and process IDs may differ."""
import argparse
import json
from pathlib import Path


def compare(first, second, cpu):
    read = lambda p: json.loads(p.read_text())
    ref = read(first/"REFERENCE.json")
    control = read(cpu)["books"]["reference"]
    roles = ("OPEN_BUY","OPEN_SELL","CLOSE_BUY","CLOSE_SELL")
    if set(ref["workers"]) != set(roles) or len(control) != 2:
        raise ValueError("incomplete baseline")
    for p in (first,second):
        for mode in ("REFERENCE","RESUME"):
            res = read(p/(mode+".json"))
            if res["books"] != control or set(res["workers"]) != set(roles):
                raise ValueError("book or role mismatch")
            for r in roles:
                keys = ("device","score_hash","rows","last_batch","inference_rows")
                if any(res["workers"][r][k] != ref["workers"][r][k] for k in keys):
                    raise ValueError("projection mismatch: "+r)
        for role in roles:
            if read(p/role/"WEIGHTS.json") != read(first/role/"WEIGHTS.json"):
                raise ValueError("weight delta mismatch: "+role)
    return dict(same_seed_fresh_launches=2,experts_per_launch=4,
                same_device_scores_equal=True,native_books_equal_cpu=True,
                weight_deltas_equal=True,
                seconds_to_books=[read(p/"REFERENCE.json")["wall_from_dispatch_s"] for p in (first,second)],
                seconds_to_restarted_books=[read(p/"RESUME.json")["wall_from_dispatch_s"] for p in (first,second)])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("first","second","cpu","receipt"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    result=compare(a.first,a.second,a.cpu)
    with a.receipt.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
