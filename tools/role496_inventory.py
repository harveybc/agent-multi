"""Inventory and regenerate forward inputs only; never read forward returns/labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tools.audit_g3_producers import producers, rebuild


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inventory(a):
    h=pd.Timedelta(hours=1)
    start=pd.Timestamp('2025-01-01',tz='UTC')
    stop=pd.Timestamp('2026-01-01',tz='UTC')
    bars=a.market/'bars.parquet'
    canonical=pd.read_parquet(bars).set_index('timestamp')
    m=json.loads((a.market/'manifest.json').read_text())
    assert digest(bars)==m['source_sha256']
    raw=canonical.loc['2025']
    closed=json.loads((a.market/'closures.json').read_text())
    wanted=pd.date_range(start,stop,inclusive='left',freq='h')
    for lo,hi in closed:
        wanted=wanted[(wanted<pd.Timestamp(lo))|(wanted>=pd.Timestamp(hi))]
    assert raw.index.equals(wanted) and (raw.available_at==raw.index+h).all()
    audit=json.loads(a.audit.read_text())
    cols=audit['scaler']['columns']
    prev=pd.read_parquet(a.market/'store.parquet',columns=['timestamp',*cols]).set_index('timestamp')
    # Full original prehistory and pre-2025 state. This checks reconstructibility,
    # not eligibility of the 2023 forecaster for a fresh nominal 2025 fold.
    quotes=canonical[['BidOpen','BidHigh','BidLow','BidClose']].set_axis(['OPEN','HIGH','LOW','CLOSE'],axis=1)
    quotes=pd.concat([pd.read_parquet(a.history/f) for f in ('WARMUP_OHLC.parquet','OHLC.parquet')]+[quotes])
    assert quotes.index.is_monotonic_increasing and quotes.index.is_unique
    d=a.snapshot
    loaded=producers(dict(core_producer=str(d/'core_selection_bundle.py'),
        producer_settings=dict(compatibility_path=str(d/'stl-producer-compat-20261111'),
        technical_package=str(d/'pandas_ta'),technical_generator=str(d/'normalize_phase1b.py'),
        predictor_root=str(d/'predictor'))))
    args=cols,audit['producer_state'],json.loads((a.history/'CLOSURES.json').read_text()),loaded
    f=rebuild(quotes,*args)
    fixed=[c for c in cols if not c.startswith(('rg.gmm.','kf.'))]
    ts=prev.loc['2024'].index
    np.testing.assert_allclose(f.loc[ts,fixed],prev.loc[ts,fixed],rtol=1e-7,atol=1e-8,equal_nan=True)
    complete=np.isfinite(f.loc[raw.index]).all(axis=1)
    assert len(cols)==61 and len(fixed)==56 and complete.all()
    # Test all 13 history slots at an interior 2025 cut (future quotes removed).
    cut=raw.index[len(raw)//2]
    past=rebuild(quotes.loc[:cut],*args).iloc[-25::2]
    assert past.shape==(13,61)
    np.testing.assert_allclose(past,f.loc[past.index],rtol=1e-9,atol=1e-10)
    f.loc[raw.index].to_parquet(a.features)
    r=dict(year=2025,source_sha256=digest(bars),first_bar=str(raw.index[0]),
           last_bar=str(raw.index[-1]),rows=len(raw),calendar_expected_hours=len(wanted),
           missing_hours=0,availability='bar-start UTC + 1h (source convention, not delivery receipt)',
           archived_features_end=str(prev.index[-1]),admitted_prices=True,ordered_columns=cols,
           rows_with_all_61_finite=int(complete.sum()),prefix_check_bar=str(cut),
           parity_2024_fixed_channels=len(fixed),parity_2024_rows=len(ts),
           historical_state_sha256=digest(a.audit),feature_parquet_sha256=digest(a.features),
           calendar_sha256=digest(a.market/'closures.json'),calendar_asof_receipts_verified=False,
           forward_predictions_verified=False,new_returns_read=False)
    a.out.write_text(json.dumps(r,indent=2)+'\n')
    print(r['rows_with_all_61_finite'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('market','history','snapshot','audit','features','out'):
        p.add_argument(k,type=Path)
    inventory(p.parse_args())
