"""Cross frozen flat/occupied signals on TRAIN and replay matched positions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from role605_sequential import ARMS, BASE, simulate

MANAGERS = (7, 19, 0)
TERMS = ('direction', 'entry_bar_abs', 'entry_price', 'units', 'stop_loss', 'take_profit')


def quarter_changes(trace, capital):
    stamps = np.array([t for t, _ in trace], dtype='datetime64[ns]')
    bounds = np.arange('2020-01', '2024-04', 3, dtype='datetime64[M]').astype('datetime64[ns]')
    # A bar ending at midnight belongs to the interval it just completed.
    cuts = stamps.searchsorted(bounds, side='right')
    if cuts[0] or cuts[-1] != len(trace) or min(np.diff(cuts)) <= 0 or np.any(stamps[1:] <= stamps[:-1]):
        raise ValueError('quarter coverage')
    return np.diff([capital] + [trace[i-1][1] for i in cuts[1:]])


def describe(x):
    x = np.asarray(x)
    return dict(total=float(x.sum()), mean=float(x.mean()), median=float(np.median(x)),
                positive=int((x >= .005).sum()), negative=int((x <= -.005).sum()),
                n=len(x), minimum=float(x.min()), maximum=float(x.max()))


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def matched(env, ids, stamps, props, streams):
    from app.decision_attribution import fork_env
    env.reset()
    cases = []
    for i, prop in enumerate(props):
        assert env.rows[env.bar] == ids[i] and env.engine.pos is None
        if prop:
            for arm, side in [('original', int(prop)), ('inverse', 3-int(prop))]:
                opened = fork_env(env)
                opened.step(side)
                signature = []
                for manager in MANAGERS:
                    e = fork_env(opened)
                    while e.engine.pos is not None:
                        e.step(int(streams[manager][e.rows[e.bar]]))
                    assert len(e.engine.trades) <= 1
                    t = next(iter(e.engine.trades), None)
                    terms = {k: t[k] if t else None for k in TERMS}
                    signature.append(terms)
                    net = t['net_usd'] if t else 0.
                    np.testing.assert_allclose(e.engine.balance-e.engine.cfg.capital, net, atol=1e-7, rtol=0)
                    cases.append(dict(utc_ns=int(stamps[i]), arm=arm, signal=side, manager=manager,
                                      filled=int(bool(t)), **terms, exit_bar=t['exit_bar_abs'] if t else None,
                                      reason=t['close_reason'] if t else None, net=net))
                assert signature[0] == signature[1] == signature[2]
        env.step(0)
    assert env.finished and not env.engine.trades
    return cases


def run(dest):
    from role599_critic_fork import PARENT, ROOT, PERIODS, p, market_for
    from role601_open_wait import PINS
    spec = p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT, {k:v for k,v in spec['files'].items()
                            if k.startswith(('data/', 'engine/')) or k=='SUPPORT_RECIPE.json'})
    market = market_for(PARENT, spec, p.read(ROOT/'model/61/bundle/RECIPE.json'))
    env = p.environment(market, p.read(PARENT/'RISK.json'), 6, PERIODS['TRAIN'], .99)
    env.reset()
    sl = slice(env.bar, env.engine.last)
    ids = env.rows[sl][env.valid[sl]]
    stamps = market.inputs.row_ts_ns[ids]
    assert len(ids) == 24025 and np.all(np.diff(stamps)>0)
    assert stamps[0] >= np.datetime64('2020','ns').astype(int) and stamps[-1] < np.datetime64('2024','ns').astype(int)
    streams = {}
    for s in (7, 19):
        path = Path.home()/f'.local/state/agent-multi/attribution600/actions-{s}.npz'
        assert p.file_sha(path) == PINS[s]
        with np.load(path) as pack:
            streams[s] = pack['native']
            if s == 7:
                a, b = streams[7][ids], pack['fixed'][ids]
                props = np.where((a!=b)&((a==0)|(b==0)), np.maximum(a,b), 0)
    assert np.count_nonzero(props) == 198
    streams[0] = np.zeros_like(streams[7])
    ref = {(r['seed'], r['arm']):r for r in p.read(BASE/'605_sequential_open/accounts-0.json')}
    accounts, quarters, changes = [], [], {}
    for s in (7, 19):
        for arm in ARMS:
            for manager in MANAGERS:
                stats, _ = simulate(env, ids, stamps, streams[s][ids], props, arm,
                                    position_actions=streams[manager][ids])
                if manager == s:
                    assert dict(seed=s, **stats) == ref[s,arm]
                q = quarter_changes(env.equity_trace, env.engine.cfg.capital)
                np.testing.assert_allclose(q.sum(), stats['net'], atol=1e-6, rtol=0)
                changes[s,arm,manager] = q
                accounts.append(dict(flat=s, manager=manager, **stats))
                quarters.extend(dict(flat=s, arm=arm, manager=manager, quarter=f'{2020+i//4}Q{1+i%4}',
                                     equity_change_usd=v) for i,v in enumerate(q))
    cases = matched(env, ids, stamps, props, streams)
    net = {(r['utc_ns'],r['arm'],r['manager']):r['net'] for r in cases}
    filled = {a:{r['utc_ns'] for r in cases if r['arm']==a and r['filled']} for a in ('original','inverse')}
    common = sorted(set.intersection(*filled.values()))
    assert len(cases) == 198*6 and common
    matched_stats = {}
    for m in MANAGERS:
        matched_stats[f'original-inverse/{m}'] = describe([net[t,'original',m]-net[t,'inverse',m] for t in common])
    for arm in ('original','inverse'):
        for m,n in ((19,7),(7,0),(19,0)):
            matched_stats[f'{arm}/{m}-{n}'] = describe([net[t,arm,m]-net[t,arm,n] for t in common])
    contrasts = {}
    for s in (7,19):
        for m in MANAGERS:
            for alt in ('inverse','native'):
                contrasts[f'{s}/original-{alt}/{m}'] = describe(changes[s,'original',m]-changes[s,alt,m])
        for arm in ARMS:
            for m,n in ((19,7),(7,0),(19,0)):
                contrasts[f'{s}/{arm}/{m}-{n}'] = describe(changes[s,arm,m]-changes[s,arm,n])
    a,b,c,d = (changes[s,'native',m] for s,m in ((7,7),(19,7),(7,19),(19,19)))
    flat, occupied = ((b-a)+(d-c))/2, ((c-a)+(d-b))/2
    np.testing.assert_allclose(flat+occupied, d-a, atol=1e-8)
    result = dict(decision='stage_stability_train_only_no_promotion', decisions=len(ids), proposals=198,
                  reference_books=6, accounts=accounts, quarterly_contrasts=contrasts,
                  native_gap={k:describe(v) for k,v in [('total',d-a),('flat',flat),('occupied',occupied)]},
                  filled={k:len(v) for k,v in filled.items()}, matched_count=len(common), matched=matched_stats)
    dest.mkdir(parents=True, exist_ok=True)
    save_csv(dest/'quarters.csv', quarters)
    save_csv(dest/'positions.csv', cases)
    (dest/'RESULT.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
