#!/usr/bin/env python3
"""BTC trend ensemble (long / cash, no leverage). Keep next to btc_smc_backtest.py.
Usage: python btc_trend_backtest.py data.csv [--fee 0.001]
Ten daily trend rules each vote; the share voting "up" is the share of the account held in BTC.
Decided on the daily close, traded at the next day's open."""
import argparse
import numpy as np, pandas as pd
import btc_smc_backtest as b

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--fee", type=float, default=0.0)
ap.add_argument("--slippage", type=float, default=0.001)
a = ap.parse_args()
d = b.load_csv(a.csv, "4h")
day=d.close.resample('1D').last().dropna()
rules={}
for n in (50,100,150,200): rules[f'sma{n}']=(day>day.rolling(n).mean()).astype(float)
for f,s in ((10,50),(20,100),(50,200)): rules[f'ema{f}_{s}']=(day.ewm(span=f,adjust=False).mean()>day.ewm(span=s,adjust=False).mean()).astype(float)
for e,x in ((20,10),(55,20),(100,50)):
    st=0; out=[]
    up=day.rolling(e).max().shift(); dn=day.rolling(x).min().shift()
    for c,u,l in zip(day,up,dn):
        if c>u: st=1
        elif c<l: st=0
        out.append(st)
    rules[f'don{e}_{x}']=pd.Series(out,index=day.index,dtype=float)
R=pd.DataFrame(rules)
def sim(target,start,end,cost=a.slippage + a.fee):
    # target known at day close, traded at next day's open
    o=d.open.resample('1D').first().dropna(); c=day
    t=target.shift().fillna(0)
    o,c,t=o[start:end],c[start:end],t[start:end]
    cash,q=10000.0,0.0; eq=[]; last=None; n=0
    for op,cl,w in zip(o,c,t):
        if last is None or abs(w-last)>=0.2 or (w in (0,1) and w!=last):
            val=cash+q*op; dq=w*val/op-q
            if abs(dq)>1e-12:
                if dq>0: dq=min(dq,cash/(op*(1+cost)))
                cash-=dq*op+abs(dq)*op*cost; q+=dq; n+=1
            last=w
        eq.append(cash+q*cl)
    e=pd.Series(eq,index=c.index); r=e.pct_change().dropna()
    bh=c/o.iloc[0]
    return dict(ret=e.iloc[-1]/1e4-1,dd=(e/e.cummax()-1).min(),sharpe=r.mean()/r.std()*365**.5,trades=n,bh=bh.iloc[-1]-1,bhdd=(c/c.cummax()-1).min()),e

print(f"\n{'Period':<12}{'Strategy':>11}{'Buy&hold':>11}{'Max DD':>9}{'B&H DD':>9}{'Sharpe':>8}{'Trades':>8}")
periods = [("All", None, None), ("2018-2022", "2018-01-01", "2022-12-31"), ("2023-end", "2023-01-01", None)]
periods += [(str(y), f"{y}-01-01", f"{y}-12-31") for y in sorted(set(day.index.year))]
for name, s, e in periods:
    if len(day[s:e]) < 2:
        continue
    m, eq = sim(R.mean(axis=1), s, e)
    print(f"{name:<12}{m['ret']:>+11.1%}{m['bh']:>+11.1%}{m['dd']:>9.1%}{m['bhdd']:>9.1%}{m['sharpe']:>8.2f}{m['trades']:>8}")
    if name == "All":
        eq.to_csv("trend_equity.csv", header=["equity"])
        import matplotlib.pyplot as plt
        hold = day[eq.index] / d.open.iloc[0] * 10_000
        fig, (top, bot) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[3, 1])
        top.plot(eq, label="Strategy"); top.plot(hold, label="Buy & hold", alpha=0.6)
        top.axvline(pd.Timestamp("2023-01-01", tz="UTC"), ls="--", c="grey", label="test period starts")
        top.set_yscale("log"); top.set_ylabel("Equity ($, log scale)"); top.legend(); top.grid(alpha=0.3)
        bot.plot((eq / eq.cummax() - 1) * 100); bot.plot((hold / hold.cummax() - 1) * 100, alpha=0.6)
        bot.set_ylabel("Drawdown %"); bot.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig("trend_equity.png", dpi=130)
        print(f"{'':<12}final equity ${eq.iloc[-1]:,.0f} from $10,000")
print("\nChart saved to trend_equity.png")
print(f"Hold in BTC after the latest complete daily close: {R.iloc[-2].mean():.0%}")

plt.show()
