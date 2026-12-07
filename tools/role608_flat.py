"""Attribute flat-policy differences at fixed position management on TRAIN."""
import json
from pathlib import Path
import sys

import numpy as np

from role607_stability import BASE, quarter_changes, save_csv, simulate


def split(a, b):
    timing = (a != b) & ((a == 0) | (b == 0))
    side = (a != b) & (a != 0) & (b != 0)
    np.testing.assert_array_equal(timing | side, a != b)
    return timing, side


def weekly_case(snapshot, action, baseline, ids, start, stop):
    from app.decision_attribution import fork_env
    env = fork_env(snapshot)
    origin = env.bar + 1
    for j in range(start, stop):
        assert env.rows[env.bar] == ids[j]
        env.step(int(action if j == start else baseline[j]))
    book = env.engine.trades
    assert env.engine.pos is None
    initial = [t for t in book if t['entry_bar_abs'] == origin]
    assert len(initial) <= 1
    if initial:
        assert initial[0]['direction'] == {1:1, 2:-1}[int(action)]
    direct = sum(t['net_usd'] for t in initial)
    later = sum(t['net_usd'] for t in book if t['entry_bar_abs'] != origin)
    net = env.engine.balance-env.engine.cfg.capital
    np.testing.assert_allclose(direct+later, net, atol=1e-7, rtol=0)
    return len(initial), direct, later, net, len(book)-len(initial)


def run(dest):
    from role599_critic_fork import PARENT, ROOT, PERIODS, p, market_for
    from role601_open_wait import PINS
    spec = p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/', 'engine/')) or k=='SUPPORT_RECIPE.json'})
    market = market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    env = p.environment(market,p.read(PARENT/'RISK.json'),6,PERIODS['TRAIN'],.99)
    env.reset()
    sl = slice(env.bar,env.engine.last)
    ids = env.rows[sl][env.valid[sl]]
    ts = market.inputs.row_ts_ns[ids]
    assert len(ids)==24025 and np.all(np.diff(ts)>0)
    assert ts[0]>=np.datetime64('2020','ns').astype(int) and ts[-1]<np.datetime64('2024','ns').astype(int)
    actions = {}
    for s in (7,19):
        path = Path.home()/f'.local/state/agent-multi/attribution600/actions-{s}.npz'
        assert p.file_sha(path)==PINS[s]
        with np.load(path) as pack:
            actions[s] = pack['native'][ids]
    a,b = actions.values()
    timing,side = split(a,b)
    reference = p.read(BASE/'607_stage_stability/RESULT.json')['accounts']
    q,accounts = {},{}
    for key,flat in [('7',a),('timing19',np.where(timing,b,a)),
                     ('side19',np.where(side,b,a)),('19',b)]:
        stats,_ = simulate(env,ids,ts,flat,np.zeros_like(a),'native',position_actions=a)
        q[key] = quarter_changes(env.equity_trace,env.engine.cfg.capital)
        accounts[key] = {k:stats[k] for k in ('trades','net','dd','costs','gross')}
        if key in ('7','19'):
            ref = next(r for r in reference if r['flat']==int(key) and r['manager']==7 and r['arm']=='native')
            for k in (*accounts[key], 'decisions', 'balance', 'ret'):
                assert stats[k]==ref[k], (key,k,stats[k],ref[k])
    qt = ((q['timing19']-q['7'])+(q['19']-q['side19']))/2
    qs = ((q['side19']-q['7'])+(q['19']-q['timing19']))/2
    np.testing.assert_allclose(qt+qs,q['19']-q['7'],rtol=0,atol=1e-7)
    quarters = [dict(quarter=f'{2020+i//4}Q{i%4+1}',timing=qt[i],side=qs[i],
                     **{k:v[i] for k,v in q.items()}) for i in range(16)]
    # Unix epoch is Thursday: day 3 begins the first Sunday-to-Saturday bucket.
    weeks = (ts.astype('datetime64[ns]').astype('datetime64[D]').astype(int)-3)//7
    env.reset()
    rows = []
    for i in range(len(ids)):
        assert env.rows[env.bar]==ids[i]
        if a[i]!=b[i]:
            stop = weeks.searchsorted(weeks[i],side='right')
            u,v = [weekly_case(env,act,a,ids,i,stop) for act in (a[i],b[i])]
            kind = '19_opens' if a[i]==0 else '19_waits' if b[i]==0 else 'opposite'
            if kind=='opposite':
                assert u[0]==v[0]
            if not (u[0] or v[0]):
                assert u==v
            rows.append(dict(utc_ns=int(ts[i]),stop_utc_ns=int(ts[stop-1]),kind=kind,
                             action7=int(a[i]),action19=int(b[i]),filled7=u[0],filled19=v[0],
                             later_trades7=u[4],later_trades19=v[4],order7=u[1],order19=v[1],
                             total7=u[3],total19=v[3],direct=v[1]-u[1],later=v[2]-u[2],net=v[3]-u[3]))
        env.step(0)
    assert env.finished and not env.engine.trades
    local = {}
    for kind in ('19_opens','19_waits','opposite'):
        group = [r for r in rows if r['kind']==kind]
        usable = [r for r in group if r['filled7'] or r['filled19']]
        local[kind] = dict(attempts=len(group),executable=len(usable),
                           means={k:float(np.mean([r[k] for r in usable])) for k in
                                  ('direct','later','net')} if usable else None)
    dest.mkdir(parents=True,exist_ok=True)
    save_csv(dest/'cases.csv',rows)
    save_csv(dest/'quarters.csv',quarters)
    result = dict(decision='flat_disagreement_train_diagnostic_no_promotion',manager=7,
                  decisions=len(ids),accounts=accounts,local=local,
                  contributions={k:dict(net=float(v.sum()),positive=int((v>=.005).sum()),
                                        negative=int((v<=-.005).sum())) for k,v in [('timing',qt),('side',qs)]})
    (dest/'RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
