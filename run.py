"""One command: archived real data, all comparisons, no synthetic fallback."""
import argparse, hashlib, json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import calibrate, risk_table, PATHS
from engine import simulate, target_at, CAPITAL
ROOT = Path(__file__).resolve().parent
ASSETS = ('BTC','ETH','SOL','HYPE')
HOUR = pd.Timedelta(hours=1)


def read_data(z, asset, meta):
    def raw(name): return json.loads(z.read(name))
    d=pd.read_csv(z.open(f'panels/{asset}.csv')).set_index('time')
    d.index=pd.to_datetime(d.index,utc=True)
    hours=pd.date_range(meta['train_start'],meta['end'],freq='h')
    assert d.index.equals(hours),'Incomplete hourly data'
    for leg in ('spot','perp'):
        c=pd.DataFrame(raw(f'raw/{asset}/{leg}_candles.json'))
        c.index=pd.to_datetime(c.t,unit='ms',utc=True)+HOUR
        c=c[['c','h','l']].astype(float).reindex(hours)
        np.testing.assert_allclose(c.c,d[leg],rtol=1e-12,atol=1e-10)
        assert (c.l<=c.c).all() and (c.c<=c.h).all()
        d[f'{leg}_high'],d[f'{leg}_low']=c.h,c.l
    f=pd.DataFrame([r for n in sorted(z.namelist()) if n.startswith(f'raw/{asset}/funding_') for r in raw(n)])
    f.index=pd.to_datetime(f.time,unit='ms',utc=True).dt.floor('h')
    np.testing.assert_allclose(f[['fundingRate','premium']].astype(float).reindex(hours),d[['rate','premium']],atol=1e-12,rtol=0)
    a=pd.DataFrame(raw('raw/aave_apy.json')['data']);a.index=pd.to_datetime(a.timestamp,utc=True)+pd.Timedelta(days=1)
    apy=a.apyBase.astype(float).dropna().sort_index().reindex(hours,method='ffill',tolerance=pd.Timedelta(hours=48))
    np.testing.assert_allclose(apy,d.apy_pct,rtol=0,atol=1e-10)
    assert np.isfinite(d.to_numpy()).all() and (d[['spot','perp']]>0).all().all() and (d.apy_pct>-100).all()
    return d


def prepare(d,start,end,lev,cal,risk,recompute):
    schedule,stress,params,risks={},{},[],[]
    for t in pd.date_range(start,end,freq='7D',inclusive='left'):
        train=d.loc[(d.index>=t-pd.Timedelta(days=60))&(d.index<t)]
        assert len(train)==1440 and train.index[-1]<t
        m=calibrate(train)
        if recompute: g,seminar=risk_table(train,m,lev,PATHS)
        else:
            c=cal.loc[cal.effective_utc==t].iloc[0]
            for k,v in m.items():
                if k!='phi_constrained': np.testing.assert_allclose(v,c[k],rtol=1e-8,atol=1e-12)
            g=risk.loc[risk.effective_utc==t,['hours','basis','alpha']].copy();seminar=float(c.seminar_alpha)
        assert len(g) and np.isfinite(g.to_numpy()).all() and g.alpha.between(0,1,inclusive='neither').all()
        schedule[t]=m,g
        moves=[max(0.,(train.perp_high/train.perp.shift(h)-1).max()) for h in (1,2,3)]
        stress[t]=moves[0],max(moves)
        params.append(dict(effective_utc=t,train_start=train.index[0],train_end=train.index[-1],n=len(train),seminar_alpha=seminar,stress_1h=moves[0],stress_3h=max(moves),**m))
        risks.append(g.assign(effective_utc=t))
    m,g=schedule[start];b=d.loc[start-HOUR,'perp']/d.loc[start-HOUR,'spot']-1
    return schedule,stress,params[0]['seminar_alpha'],max(target_at(g,b,3),target_at(g,b,24)),pd.DataFrame(params),pd.concat(risks)


def lend(test):
    eq=CAPITAL*((1+test.apy_pct.shift().fillna(0)/100)**(1/8760)).cumprod()
    return pd.DataFrame({'equity':eq,'lending_interest':eq.diff().fillna(0)})


def metrics(log,aave):
    eq=log.equity
    def daily(x):
        v=x[x.index.hour==0].copy();v.iloc[0]=CAPITAL
        return v.pct_change().dropna()
    def sharpe(r): return np.sqrt(365)*r.mean()/r.std(ddof=1) if r.std(ddof=1)>1e-14 else np.nan
    r=daily(eq);days=(eq.index[-1]-eq.index[0]).total_seconds()/86400
    sums={k:log[k].sum() if k in log else 0. for k in 'funding basis_pnl fees slip fixed turnover liquidation_residual lending_interest'.split()}
    a=log['action'] if 'action' in log else pd.Series('',index=log.index)
    costs=sums['fees']+sums['slip']+sums['fixed']
    np.testing.assert_allclose(eq.iloc[-1]-CAPITAL,sums['funding']+sums['basis_pnl']+sums['lending_interest']-costs-sums['liquidation_residual'],rtol=0,atol=1e-6)
    return dict(days=days,final_equity=eq.iloc[-1],net_pnl=eq.iloc[-1]-CAPITAL,annual_return_pct=100*((eq.iloc[-1]/CAPITAL)**(365/days)-1),sharpe_zero=sharpe(r),sharpe_vs_aave=sharpe(r-daily(aave.equity)),max_drawdown_pct=100*(1-eq/eq.cummax().clip(lower=CAPITAL)).max(),turnover_multiple=sums['turnover']/CAPITAL,transaction_costs=costs,rebalances=a.isin(['lower','upper']).sum(),lower_rebalances=(a=='lower').sum(),upper_rebalances=(a=='upper').sum(),liquidations=(a=='liquidation').sum(),**sums)


def run(args):
    if version('fractal-defi')!='1.4.0': raise RuntimeError('Use fractal-defi==1.4.0')
    if not args.data.is_file(): raise FileNotFoundError(f'{args.data}: add frozen data.zip or run download_data.py, then pass --data data_new.zip')
    z=ZipFile(args.data);meta=json.loads(z.read('manifest.json'))
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    for name,h in meta['raw_sha256'].items(): assert hashlib.sha256(z.read(name.replace('\\','/'))).hexdigest()==h,name
    for a,h in meta['sha256'].items(): assert hashlib.sha256(z.read(f'panels/{a}.csv')).hexdigest()==h,a
    for name,h in meta.get('cache_sha256', {}).items(): assert hashlib.sha256(z.read(name)).hexdigest()==h,name
    names=set(z.namelist())
    has_cache={'calibrations.csv','risk_tables.csv'} <= names
    args.recompute_mc=args.recompute_mc or not has_cache
    cal=pd.read_csv(z.open('calibrations.csv'),parse_dates=['effective_utc']) if has_cache else pd.DataFrame(columns=['asset'])
    risk=pd.read_csv(z.open('risk_tables.csv'),parse_dates=['effective_utc']) if has_cache else pd.DataFrame(columns=['asset'])
    old=pd.read_csv(z.open('previous_audit.csv')) if 'previous_audit.csv' in names else None
    if not has_cache: print('Fresh dataset: recalculating Monte Carlo tables',flush=True)
    if old is None: print('No previous audit for this dataset: reference comparison skipped',flush=True)
    start,end=pd.Timestamp(meta['start']),pd.Timestamp(meta['end'])
    rows,regimes,forecasts,parameters,risks,checks=[],[],[],[],[],[];selected={}
    with ZipFile(out/'logs.zip','w',ZIP_DEFLATED,compresslevel=5) as logs:
        for asset in args.assets:
            print(f'{asset}: validate data and calibration',flush=True)
            d=read_data(z,asset,meta);test=d.loc[start:end];spec=meta['specs'][asset];lev=spec['max_leverage'];lim=spec['first_tier_limit'] or np.inf
            schedule,stress,seminar,initial,c,g=prepare(d,start,end,lev,cal[cal.asset==asset],risk[risk.asset==asset],args.recompute_mc)
            parameters.append(c.assign(asset=asset));risks.append(g.assign(asset=asset))
            m,grid=schedule[start];aave=lend(test);basis=d.perp/d.spot-1;prev=basis.shift().loc[test.index];pred=pd.Series(index=test.index,dtype=float)
            for t in test.index:
                if t in schedule: current=schedule[t][0]
                pred.loc[t]=current['mean']+current['phi']*(prev.loc[t]-current['mean'])
            for name,x in [('OU fixed',m['mean']+m['phi']*(prev-m['mean'])),('OU rolling',pred),('persistence',prev)]: forecasts.append(dict(asset=asset,model=name,rmse_bp=1e4*np.sqrt(((basis.loc[test.index]-x)**2).mean())))
            selected[asset]={'Aave':aave}
            def record(protocol,policy,log,cap=0):
                row=dict(asset=asset,protocol=protocol,strategy=policy,target_short_leverage=cap,**metrics(log,aave));rows.append(row)
                logs.writestr(f'{asset}/{protocol}_{cap:g}_{policy}.csv',log.to_csv(index_label='time'))
                pnl=log.equity.diff();pnl.iloc[0]=log.equity.iloc[0]-CAPITAL
                for split,group in [('basis',np.where(prev>=m['mean'],'above','below')),('quarter',test.index.tz_localize(None).to_period('Q').astype(str))]:
                    for name,val in pnl.groupby(group): regimes.append(dict(asset=asset,protocol=protocol,strategy=policy,target_short_leverage=cap,split=split,regime=name,hours=len(val),net_pnl=val.sum()))
                return row
            record('lending','Aave USDC',aave)
            def trade(policy,alpha=initial,high=True,immediate=True,stress_on=False,cap=None,hold=168,economic=False):
                active=(stress if policy=='rolling' else {start:stress[start]}) if stress_on else None
                return simulate(test,policy,alpha,m,grid,lev,schedule if policy=='rolling' else None,lim,high=high,immediate=immediate,stress=active,leverage_target=cap,hold=hold,economic=economic)
            for protocol in ('close_lag','high_lag','high_immediate','high_immediate_stress'):
                policies=['rolling'] if protocol.endswith('stress') else ['seminar','OU static','dynamic','rolling']
                if protocol=='high_immediate': policies+=['static 1x']
                for policy in policies:
                    alpha=seminar if policy=='seminar' else initial
                    if policy=='static 1x': b=prev.iloc[0];alpha=(1+b)/(2+b)
                    log=trade(policy,alpha,protocol!='close_lag',protocol.startswith('high_immediate'),protocol.endswith('stress'));row=record(protocol,policy,log)
                    if old is not None:
                        ref=old[(old.asset==asset)&(old.protocol==protocol)&(old.strategy==policy)].iloc[0];delta=abs(row['net_pnl']-ref.net_pnl)
                        checks.append(dict(asset=asset,protocol=protocol,strategy=policy,pnl_difference=delta))
                        if not args.recompute_mc: assert delta<2e-6,(asset,protocol,policy,delta)
                    if (protocol,policy) in [('close_lag','dynamic'),('high_immediate','static 1x'),('high_immediate_stress','rolling')]:selected[asset][protocol+' '+policy]=log
            for cap in (1,2,3):
                first=[]
                for policy in ('OU static','dynamic','rolling'):
                    log=trade(policy,stress_on=True,cap=cap);record('matched',policy,log,cap);first.append([log.equity.iloc[0],log.eth.iloc[0]])
                    if cap==2:selected[asset]['2x '+policy]=log
                np.testing.assert_allclose(first,np.tile(first[0],(3,1)),atol=1e-7,rtol=0)
            if args.economic:
                for hold in (336,720):record(f'economic_{hold//24}d','rolling',trade('rolling',stress_on=True,cap=2,hold=hold,economic=True),2)
            pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);print(f'{asset}: completed',flush=True)
    for name,data in [('calibrations',pd.concat(parameters)),('risk_tables',pd.concat(risks)),('forecast_accuracy',pd.DataFrame(forecasts)),('regimes',pd.DataFrame(regimes)),('reproduction',pd.DataFrame(checks,columns=['asset','protocol','strategy','pnl_difference']))]:data.to_csv(out/f'{name}.csv',index=False)
    table=pd.DataFrame(rows);draw(table,selected,out)
    (out/'experiment.json').write_text(json.dumps(dict(engine=version('fractal-defi'),data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),start=str(start),end=str(end),train_days=60,step_days=7,paths=PATHS,recomputed_mc=args.recompute_mc,economic=args.economic,assets=args.assets,source=meta['sources']),indent=2),encoding='utf-8')
    print(table[['asset','protocol','strategy','target_short_leverage','net_pnl','liquidations','rebalances']].round(4).to_string(index=False));print('Done:',out)


def draw(table,selected,out):
    fig,axes=plt.subplots(len(selected),3,figsize=(15,3.1*len(selected)),squeeze=False)
    for (asset,series),ax in zip(selected.items(),axes):
        for name,d in series.items():
            ax[0].plot(d.index,d.equity,label=name,lw=1);ax[1].plot(d.index,100*(d.equity/d.equity.cummax().clip(lower=CAPITAL)-1),lw=1)
            if 'alpha' in d and name in ('2x rolling','close_lag dynamic','high_immediate_stress rolling'):
                ax[2].plot(d.index,100*d.alpha.where(d.eth>0),label=name,lw=1)
                if name=='2x rolling':
                    for col,ls in [('lower','--'),('target',':')]:ax[2].plot(d.index,100*d[col].where(d.eth>0),ls=ls,lw=.9,label=col)
        for a,title in zip(ax,['Equity (USDC)','Drawdown (%)','Margin (%)']):a.set_title(asset+' '+title);a.grid(alpha=.2);a.tick_params(axis='x',rotation=20)
        ax[0].legend(fontsize=6);ax[2].legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/'curves.png',dpi=150);plt.close(fig)
    q=table[table.protocol=='matched'];fig,ax=plt.subplots(1,len(selected),figsize=(4*len(selected),4),squeeze=False)
    for a,asset in zip(ax[0],selected):
        q[q.asset==asset].pivot(index='target_short_leverage',columns='strategy',values='net_pnl').plot.bar(ax=a);a.axhline(table[(table.asset==asset)&(table.protocol=='lending')].net_pnl.iloc[0],ls='--',color='black',label='Aave');a.set_title(asset);a.set_ylabel('Net PnL (USDC)');a.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'leverage.png',dpi=150);plt.close(fig)
    chosen=table[((table.protocol=='high_immediate')&(table.strategy=='static 1x'))|(table.protocol=='high_immediate_stress')|((table.protocol=='close_lag')&(table.strategy=='dynamic'))|(table.protocol=='lending')].copy()
    chosen['label']=chosen.asset+' '+chosen.strategy;chosen['costs']=-chosen.transaction_costs;chosen['liquidation']=-chosen.liquidation_residual
    fig,ax=plt.subplots(figsize=(12,5));chosen.set_index('label')[['funding','basis_pnl','lending_interest','costs','liquidation']].plot.bar(ax=ax);ax.set_ylabel('USDC');fig.tight_layout();fig.savefig(out/'attribution.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'data.zip');p.add_argument('--out',type=Path,default=ROOT/'results');p.add_argument('--assets',nargs='+',choices=ASSETS,default=list(ASSETS));p.add_argument('--recompute-mc',action='store_true');p.add_argument('--economic',action='store_true',help='Exploratory 14/30-day carry forecasts and Aave hurdle');args=p.parse_args()
    if len(set(args.assets))!=len(args.assets):p.error('Duplicate assets')
    run(args)
