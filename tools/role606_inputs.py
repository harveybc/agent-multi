"""Recover selected inputs AND parent clock using the original frozen producers."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from tools.audit_g3_producers import TECHNICAL,producers,load_external,rebuild,sha

PARENT=Path('/var/tmp/sac70-warm-v3-20261108')
RECIPE=Path('/var/tmp/sac399-series/model/61/bundle/RECIPE.json')
DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
read=lambda p:json.loads(p.read_text())


def prepare(dest):
    spec=read(Path.home()/'.local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json')
    w=spec['producer_settings']
    old_factor=w['factor_state']
    w['factor_state']='/var/tmp/lts-mt5-startup-20261112/app/forward_pool/FX_F1_STATE.json'
    assert sha(w['factor_state'])==spec['pins'][old_factor]
    for name in [*spec['external']['paths']['daily'].values(),spec['external']['paths']['cot'],
                 spec['external']['activity_state'],w['scope'],w['cross_module'],w['bars']]:
        assert sha(name)==spec['pins'][name],name
    spec['train_end']='2026-01-01T00:00Z'  # loader reads historical sources; no fitting
    ld=producers(spec)
    ex=load_external(spec)
    raw=pd.read_parquet(w['bars']).set_index('timestamp').loc[:'2025']
    h=pd.Timedelta(hours=1)
    assert (raw.available_at==raw.index+h).all() and raw.index.is_unique
    frame=raw[['BidOpen','BidHigh','BidLow','BidClose']].set_axis(['OPEN','HIGH','LOW','CLOSE'],axis=1)
    folder=Path(next(iter(spec['external']['paths']['fx'].values()))).parent
    source=read(folder/'STATUS.json')
    rawpins={x['file']:x['sha256'] for x in source['downloads'] if 'sha256' in x}
    clock=None
    for pair in ['eurusd',*list(ex['fx'])]:
        path=folder/f'{pair.upper()}_H1.parquet'
        assert sha(path)==rawpins[path.name]
        s=pd.read_parquet(path,columns=['Time','Close']).set_index('Time').Close
        assert s.index.is_unique and s.index.is_monotonic_increasing
        if pair=='eurusd':
            clock=ex['cross'].clock_gate(s.loc['2025'],frame.CLOSE.loc['2025'])
        else:
            prior=ex['fx'][pair]
            # Verify the raw-file timestamp and close against the recovered archive.
            np.testing.assert_allclose(s.reindex(prior.loc['2024'].index),prior.loc['2024'],rtol=0,atol=1e-12)
            ex['fx'][pair]=pd.concat([prior,s.loc['2025']])
    factor=ex['factor']
    fit=pd.concat({k:ex['cross'].one_hour_returns(ex['fx'][k]) for k in factor['columns']},axis=1,join='inner')
    fit=fit[(fit.index>=pd.Timestamp(factor['fit_start'],tz='UTC'))&(fit.index<frame.index[0])]
    scale=float(np.nanstd(ex['cross'].pca_apply(fit,factor).f1))
    cross_manifest=read(Path('/var/tmp/features-candidates/eurusd_h1_cross_asset_r4/MANIFEST.json'))
    ex['factor_slope']=(scale,cross_manifest['factor_info']['fx_f1_q'])
    # The fixed main estimator serves post-fit rows; OOF overrides only on old indices.
    bundle=ex['activity']; old=bundle['times_ns']
    np.testing.assert_array_equal(frame.index.as_unit('ns').asi8[:len(old)],old)
    assert max(max(ix) for ix in bundle['prediction_rows'])<len(old)
    bundle['times_ns']=frame.index.as_unit('ns').asi8
    cols=read(PARENT/'SUPPORT_RECIPE.json')['list']['columns']
    names=read(RECIPE)['list']['columns']
    kw=dict(columns=cols,state=read(Path(w['scope'])),closures=read(PARENT/'data/closures.json'),
            loaded=ld,external=ex,technical_columns=(*TECHNICAL,'RSI','Stochastic_K','WilliamsR','ROC','price_minus_ema','hod_sin','hod_cos'))
    f=rebuild(frame,**kw)
    archived=pd.read_parquet(PARENT/'data/store.parquet',columns=['timestamp',*cols]).set_index('timestamp')
    a=archived.loc['2024']; b=f.loc[a.index]
    np.testing.assert_array_equal(np.isfinite(b),np.isfinite(a))
    np.testing.assert_allclose(b[names],a[names],rtol=1e-7,atol=1e-8,equal_nan=True)
    cut=f.loc['2025'].index[len(f.loc['2025'])//2]
    pre=rebuild(frame.loc[:cut],**kw).iloc[-25:]
    np.testing.assert_allclose(pre,f.loc[pre.index],rtol=1e-9,atol=1e-10,equal_nan=True)
    out=f.loc['2025']
    assert len(out)==6193 and out.index.equals(frame.loc['2025'].index)
    dest.mkdir(parents=True,exist_ok=True)
    out.to_parquet(dest/'parent.parquet')
    info=dict(parent_columns=len(cols),model_columns=len(names),bars=len(out),prefix=str(cut),
              parent_mask_rows_checked=len(a),selected_rows_checked=len(a),
              scope=sha(w['scope']),inputs=sha(dest/'parent.parquet'),clock=clock,
              raw_cross_hashes={k:v for k,v in rawpins.items() if k.endswith('_H1.parquet')},
              selected_finite=int(np.isfinite(out[names]).all(axis=1).sum()),
              parent_finite=int(np.isfinite(out).all(axis=1).sum()))
    (dest/'inputs.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
