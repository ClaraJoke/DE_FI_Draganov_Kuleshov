"""Download real hourly market data; no synthetic data or silent gap filling."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
API = 'https://api.hyperliquid.xyz/info'
APY = 'https://yields.llama.fi/chart/aa70268e-4b52-42bf-a116-608b370f9501'
BASE = {'BTC': 'UBTC', 'ETH': 'UETH', 'SOL': 'USOL', 'HYPE': 'HYPE'}
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
SESSION = requests.Session()
SESSION.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504], allowed_methods=['GET', 'POST'])))


def post(payload):
    r = SESSION.post(API, json=payload, timeout=(15, 90))
    r.raise_for_status()
    return r.json()


def ms(t):
    return int(t.timestamp() * 1000)


def stamp(t):
    return pd.to_datetime(t, utc=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def specification(meta, asset):
    row, = [x for x in meta['universe'] if x['name'] == asset and not x.get('isDelisted', False)]
    lev = int(row['maxLeverage'])
    tid = int(row.get('marginTableId', lev))
    tables = {int(k): v for k, v in meta.get('marginTables', [])}
    if tid in tables:
        tiers = sorted(tables[tid]['marginTiers'], key=lambda x: float(x['lowerBound']))
        if float(tiers[0]['lowerBound']) != 0 or int(tiers[0]['maxLeverage']) != lev:
            raise ValueError(f'{asset}: unexpected margin tier')
        limit = float(tiers[1]['lowerBound']) if len(tiers) > 1 else None
    elif tid < 50 and tid == lev:
        limit = None
    else:
        raise ValueError(f'{asset}: unknown margin table {tid}')
    return dict(max_leverage=lev, theta=1/(2*lev), first_tier_limit=limit, margin_table_id=tid)


def candle_prices(raw, name, end):
    d = pd.DataFrame(raw)
    if d.empty:
        raise ValueError(f'{name}: no candles')
    starts = pd.to_datetime(d.t, unit='ms', utc=True)
    if not (starts == starts.dt.floor('h')).all():
        raise ValueError(f'{name}: invalid timestamps')
    if not (pd.to_datetime(d['T'], unit='ms', utc=True) == starts + HOUR - pd.Timedelta(milliseconds=1)).all():
        raise ValueError(f'{name}: invalid close timestamps')
    d.index = pd.DatetimeIndex(starts + HOUR)
    if d.index.has_duplicates:
        raise ValueError(f'{name}: duplicate candles')
    x = d[['l','c','h']].astype(float).sort_index().loc[:end]
    if not np.isfinite(x.to_numpy()).all() or not ((x.l > 0) & (x.l <= x.c) & (x.c <= x.h)).all():
        raise ValueError(f'{name}: invalid OHLC')
    return x.c.rename(name)


def download(args):
    now = pd.Timestamp.now(tz='UTC')
    end = now.normalize() if args.end == 'latest' else stamp(args.end)
    begin = None if args.start == 'auto' else stamp(args.start)
    if end != end.normalize() or end > now.normalize() or (begin is not None and begin != begin.normalize()):
        raise ValueError('Use completed UTC dates (YYYY-MM-DD)')
    if begin is not None and (end-begin).days < 90:
        raise ValueError('Need at least 90 days including training')
    files = {}
    def save(name, obj):
        files[name] = json.dumps(obj, ensure_ascii=False, indent=2).encode('utf-8')
        return obj
    sm = save('raw/spotMeta.json', post({'type':'spotMeta'}))
    pm = save('raw/meta.json', post({'type':'meta'}))
    names = {x['index']: x['name'] for x in sm['tokens']}
    prices, specs = {}, {}
    for asset, base in BASE.items():
        pair, = [x for x in sm['universe'] if [names.get(i) for i in x['tokens']] == [base, 'USDC']]
        spot = '@' + str(pair['index'])
        specs[asset] = dict(specification(pm, asset), spot_coin=spot, perp_coin=asset, spot_base=base)
        print(f'{asset}: spot and perpetual candles', flush=True)
        legs = []
        for leg, coin in [('spot',spot),('perp',asset)]:
            # The API retains only the latest 5000 candles per interval.
            earliest = begin - HOUR if begin is not None else now.floor('h') - 5000*HOUR
            raw = save(f'raw/{asset}/{leg}_candles.json', post({'type':'candleSnapshot','req':{
                'coin':coin,'interval':'1h','startTime':ms(earliest),
                'endTime':ms(end-pd.Timedelta(milliseconds=1))}}))
            legs.append(candle_prices(raw,leg,end))
        prices[asset] = pd.concat(legs,axis=1)
    available = max(s.first_valid_index() for d in prices.values() for _,s in d.items()).ceil('D')
    if begin is None:
        begin = available
    if available > begin:
        raise ValueError(f'Requested start {begin} is unavailable; earliest common complete day {available}. Use the frozen archive or --start auto --end latest.')
    start = begin + 60*DAY
    if (end-start).days < 30:
        raise ValueError('Need 60 training days and at least 30 test days')
    hours = pd.date_range(begin,end,freq='h')
    r = SESSION.get(APY,timeout=(15,90)); r.raise_for_status()
    a = pd.DataFrame(save('raw/aave_apy.json',r.json())['data'])
    a.index = pd.to_datetime(a.timestamp,utc=True) + DAY
    if a.index.has_duplicates:
        raise ValueError('Duplicate APY dates')
    apy = a.apyBase.astype(float).dropna().sort_index().reindex(hours,method='ffill',tolerance=2*DAY).rename('apy_pct')
    hashes = {}
    for asset, price in prices.items():
        print(f'{asset}: funding history',flush=True)
        records = []
        for i,t in enumerate(hours[::240]):
            stop = min(t + 240*HOUR, hours[-1]+HOUR)-pd.Timedelta(milliseconds=1)
            records.extend(save(f'raw/{asset}/funding_{i:03}.json', post({'type':'fundingHistory','coin':asset,'startTime':ms(t),'endTime':ms(stop)})))
            time.sleep(.2)
        f = pd.DataFrame(records)
        actual = pd.to_datetime(f.time,unit='ms',utc=True)
        f.index = pd.DatetimeIndex(actual.dt.floor('h'))
        if f.index.has_duplicates or ((actual-actual.dt.floor('h'))>pd.Timedelta(minutes=1)).any():
            raise ValueError(f'{asset}: invalid funding timestamps')
        f = f[['fundingRate','premium']].astype(float).rename(columns={'fundingRate':'rate'})
        panel = price.reindex(hours).join(f).join(apy)
        if not np.isfinite(panel.to_numpy()).all() or (panel.apy_pct<=-100).any():
            raise ValueError(f'{asset}: missing or invalid data {panel.isna().sum().to_dict()}')
        data = panel.to_csv(index_label='time').encode('utf-8')
        files[f'panels/{asset}.csv'] = data; hashes[asset] = digest(data)
    save('manifest.json',dict(kind='historical',download_utc=str(now),assets=list(BASE),train_days=60,
        train_start=str(begin),start=str(start),end=str(end),specs=specs,sha256=hashes,
        raw_sha256={k:digest(v) for k,v in files.items() if k.startswith('raw/')},cache_sha256={},
        sources=['Hyperliquid public Info API','DefiLlama Aave V3 Ethereum USDC base APY'],
        apy_lag_hours=24,margin_assumption='Download-date specifications held constant historically'))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    # Publish only a completed archive; never replace a prior snapshot.
    tmp = args.out.with_suffix(args.out.suffix + '.tmp')
    if tmp.exists(): raise FileExistsError(tmp)
    try:
        with ZipFile(tmp,'x',ZIP_DEFLATED) as z:
            for name,data in files.items(): z.writestr(name,data)
        if args.out.exists():
            raise FileExistsError(args.out)
        tmp.rename(args.out)
    finally:
        if tmp.exists(): tmp.unlink()
    print(f'Data saved: {args.out}; training {begin} to {start-HOUR}; test {start} to {end}',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',default='auto',help='First training date (YYYY-MM-DD), or auto')
    p.add_argument('--end',default='latest',help='Final test date (YYYY-MM-DD), or latest')
    p.add_argument('--out',type=Path,default=ROOT/'data_new.zip')
    args=p.parse_args()
    if args.out.exists(): p.error(f'{args.out} already exists; choose a different --out')
    download(args)
