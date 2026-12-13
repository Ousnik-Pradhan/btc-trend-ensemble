#!/usr/bin/env python3
"""
BTC/USD confluence strategy (trend + price action + SMC/ICT) with backtester.

Requirements:  pip install pandas numpy matplotlib
Usage:
    python btc_smc_backtest.py yourdata.csv                     # trades 4h candles by default
    python btc_smc_backtest.py yourdata.csv --timeframe 1h
    python btc_smc_backtest.py yourdata.csv --long-only --fee 0.001
    python btc_smc_backtest.py yourdata.csv --ablation          # which modules help or hurt
    python btc_smc_backtest.py yourdata.csv --check-lookahead   # prove no future data is used

CSV columns (Binance kline format):
    Open time, Open, High, Low, Close, Volume, Close time, Quote asset volume,
    Number of trades, Taker buy base asset volume, Taker buy quote asset volume, Ignore

Timing: a signal is evaluated when a candle CLOSES and filled at the NEXT candle's open.
Swing points are only used after the candles that confirm them have closed.
"""
import argparse
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

COLUMNS = ["Open time", "Open", "High", "Low", "Close", "Volume", "Close time",
           "Quote asset volume", "Number of trades", "Taker buy base asset volume",
           "Taker buy quote asset volume", "Ignore"]


@dataclass
class Config:
    # account / execution
    initial_capital: float = 10_000.0
    slippage: float = 0.001          # 0.1% against you on every fill
    fee: float = 0.0                 # per side; 0.001 = 0.1%
    risk_per_trade: float = 0.01     # fraction of equity lost if the stop is hit
    max_leverage: float = 1.0        # 1.0 = never borrow
    allow_short: bool = True
    # indicators
    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    st_period: int = 10
    st_mult: float = 3.0
    atr_period: int = 14
    swing: int = 5                   # candles each side that define a swing point
    breakout_len: int = 20
    zone_life: int = 200             # candles an OB / FVG / supply-demand zone stays valid
    # trade management
    min_score: float = 7.0
    min_adx_breakout: float = 20.0
    reward_risk: float = 3.0         # take-profit in multiples of risk (R)
    breakeven_at: float = 1.5        # move stop to breakeven after this many R
    cooldown: int = 6                # candles to wait after an exit
    # modules switched off (used by --ablation)
    disabled: frozenset = field(default_factory=frozenset)


MODULES = ["ema", "supertrend", "htf", "order_block", "supply_demand", "fvg",
           "support_resistance", "fibonacci", "trendline", "premium_discount",
           "liquidity_sweep", "market_structure", "breakout", "candle",
           "momentum", "vwap", "killzone"]


# ---------------------------------------------------------------- data
def _to_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        v = s.iloc[0]
        unit = "us" if v > 1e14 else "ms" if v > 1e11 else "s"
        return pd.to_datetime(s, unit=unit, utc=True)
    return pd.to_datetime(s, utc=True, format="mixed")


def load_csv(path: str, timeframe: str | None = None) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=1, header=None)
    has_header = str(head.iloc[0, 0]).strip().lower().startswith("open")
    raw = pd.read_csv(path, header=0 if has_header else None,
                      names=None if has_header else COLUMNS)
    raw.columns = [c.strip().lower() for c in raw.columns]

    # Binance files can switch from milliseconds to microseconds part-way through
    t = raw["open time"]
    if pd.api.types.is_numeric_dtype(t):
        t = t.where(t < 1e14, t // 1000).where(t > 1e11, t * 1000)
    df = pd.DataFrame({c: pd.to_numeric(raw[c], errors="coerce").to_numpy()
                       for c in ["open", "high", "low", "close", "volume"]},
                      index=pd.DatetimeIndex(_to_datetime(t)))
    blank = int(df.index.isna().sum())
    if blank:
        print(f"Data warning: dropped {blank} row(s) with no Open time")
    df = df[df.index.notna()].dropna().sort_index(kind="stable")
    if df.index.has_duplicates:
        # keep the copy whose price is closest to the last candle that had a unique time
        unique = ~df.index.duplicated(keep=False)
        ref = df.close.where(unique).ffill().bfill()
        order = np.lexsort(((df.close - ref).abs().to_numpy(), df.index.asi8))
        df = df.iloc[order]
        extra = df.index.duplicated()
        print(f"Data warning: {extra.sum()} repeated Open time(s); removed the outlier copy at "
              + ", ".join(f"{x:%Y-%m-%d %H:%M}" for x in df.index[extra][:10]))
        df = df[~extra]
    if timeframe:
        src_bar = df.index.to_series().diff().median()
        data_end = df.index[-1] + src_bar
        df = df.resample(timeframe).agg({"open": "first", "high": "max", "low": "min",
                                         "close": "last", "volume": "sum"}).dropna()
        # drop a final candle that has not finished forming
        if len(df) and data_end < df.index[-1] + pd.Timedelta(timeframe):
            df = df.iloc[:-1]
    if len(df) < 500:
        raise SystemExit(f"Only {len(df)} candles; at least 500 are needed.")
    return df


# ---------------------------------------------------------------- indicators
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):  # Wilder smoothing
    return s.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = df.copy()
    h, l, c = d.high, d.low, d.close
    bar = d.index.to_series().diff().median()

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = rma(tr, cfg.atr_period)
    d["ema_f"], d["ema_m"], d["ema_s"] = ema(c, cfg.ema_fast), ema(c, cfg.ema_mid), ema(c, cfg.ema_slow)

    # RSI, MACD, ADX
    delta = c.diff()
    d["rsi"] = 100 - 100 / (1 + rma(delta.clip(lower=0), 14) / rma(-delta.clip(upper=0), 14))
    macd = ema(c, 12) - ema(c, 26)
    d["macd_hist"] = macd - ema(macd, 9)
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    pdi, mdi = 100 * rma(pdm, 14) / d.atr, 100 * rma(mdm, 14) / d.atr
    d["adx"] = rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)

    # Supertrend
    st_atr = rma(tr, cfg.st_period)
    mid = (h + l) / 2
    ub = (mid + cfg.st_mult * st_atr).to_numpy(copy=True)
    lb = (mid - cfg.st_mult * st_atr).to_numpy(copy=True)
    close = c.to_numpy()
    direction = np.ones(len(d), dtype=int)
    for i in range(1, len(d)):
        if close[i - 1] <= ub[i - 1]:
            ub[i] = min(ub[i], ub[i - 1])
        if close[i - 1] >= lb[i - 1]:
            lb[i] = max(lb[i], lb[i - 1])
        if close[i] > ub[i - 1]:
            direction[i] = 1
        elif close[i] < lb[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
    d["st_dir"] = direction

    # Rolling VWAP and volume average
    tp = (h + l + c) / 3
    d["vwap"] = (tp * d.volume).rolling(96, min_periods=20).sum() / d.volume.rolling(96, min_periods=20).sum()
    d["vol_avg"] = d.volume.rolling(20).mean()

    # Donchian channel of PREVIOUS candles
    d["don_hi"] = h.rolling(cfg.breakout_len).max().shift()
    d["don_lo"] = l.rolling(cfg.breakout_len).min().shift()

    # Higher-timeframe bias, using only higher-timeframe candles that have closed
    htf = pd.Timedelta("1D") if bar < pd.Timedelta("1D") else pd.Timedelta("7D")
    hc = c.resample(htf, label="left", closed="left").last().dropna()
    he = ema(hc, 50)
    bias = pd.Series(np.where((hc > he) & (he.diff() > 0), 1,
                              np.where((hc < he) & (he.diff() < 0), -1, 0)), index=hc.index + htf)
    d["htf"] = bias.reindex(d.index + bar, method="ffill").fillna(0).to_numpy()

    # Previous day's high / low (liquidity pools)
    day = d.index.floor("D")
    daily = d.groupby(day)[["high", "low"]].agg({"high": "max", "low": "min"}).shift()
    d["pdh"] = daily.high.reindex(day).to_numpy()
    d["pdl"] = daily.low.reindex(day).to_numpy()

    # ICT kill zones (UTC): London 07-10, New York 12-15. Only meaningful intraday.
    hour = d.index.hour
    d["killzone"] = (bar <= pd.Timedelta("1h")) & (((hour >= 7) & (hour < 10)) | ((hour >= 12) & (hour < 15)))
    return d


# ---------------------------------------------------------------- price structure + scoring
def generate_signals(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One causal pass over the candles. Row i only uses candles 0..i."""
    d = add_indicators(df, cfg)
    n, k = len(d), cfg.swing
    o, h, l, c, v = (d[x].to_numpy() for x in ["open", "high", "low", "close", "volume"])
    A = {x: d[x].to_numpy() for x in ["atr", "ema_m", "ema_s", "st_dir", "htf", "rsi", "macd_hist", "adx",
                                      "vwap", "vol_avg", "don_hi", "don_lo", "pdh", "pdl", "killzone"]}

    signal = np.zeros(n, dtype=int)
    score_l, score_s = np.zeros(n), np.zeros(n)
    stop_l, stop_s = np.full(n, np.nan), np.full(n, np.nan)
    reason = np.full(n, "", dtype=object)

    highs, lows = [], []                       # confirmed swings as (index, price)
    zones = []                                 # dicts: kind, side (+1 demand / -1 supply), top, bot, born
    structure = 0                              # +1 bullish, -1 bearish (BOS / CHoCH)
    broken_hi = broken_lo = -1
    last_sweep = {1: -999, -1: -999}
    used = cfg.disabled

    for i in range(max(k * 2, 2), n):
        atr = A["atr"][i]

        # 1) confirm swing points that happened k candles ago
        p = i - k
        if h[p] == h[p - k:i + 1].max():
            highs.append((p, h[p]))
            del highs[:-30]
        if l[p] == l[p - k:i + 1].min():
            lows.append((p, l[p]))
            del lows[:-30]
        if i < cfg.ema_slow or len(highs) < 3 or len(lows) < 3:
            continue

        # 2) market structure: break of structure / change of character
        hi_idx, hi_px = highs[-1]
        lo_idx, lo_px = lows[-1]
        bull_break = c[i] > hi_px and hi_idx != broken_hi
        bear_break = c[i] < lo_px and lo_idx != broken_lo
        if bull_break:
            structure, broken_hi = 1, hi_idx
        if bear_break:
            structure, broken_lo = -1, lo_idx

        # 3) which existing zones is this candle reacting from?
        zones = [z for z in zones
                 if i - z["born"] <= cfg.zone_life
                 and not (z["side"] == 1 and c[i] < z["bot"])
                 and not (z["side"] == -1 and c[i] > z["top"])]
        hit = {(z["kind"], z["side"]) for z in zones
               if (z["side"] == 1 and l[i] <= z["top"]) or (z["side"] == -1 and h[i] >= z["bot"])}

        # 4) liquidity sweeps: wick takes a level, candle closes back inside
        low_pools = [px for _, px in lows[-3:]] + [A["pdl"][i]]
        high_pools = [px for _, px in highs[-3:]] + [A["pdh"][i]]
        if any(l[i] < px < c[i] and l[i - 1] >= px for px in low_pools):
            last_sweep[1] = i
        if any(h[i] > px > c[i] and h[i - 1] <= px for px in high_pools):
            last_sweep[-1] = i

        body, rng = c[i] - o[i], max(h[i] - l[i], 1e-9)
        for side in (1, -1):
            if side == -1 and not cfg.allow_short:
                continue
            pts, tags = {}, []

            def add(module, group, weight, cond):
                if cond and module not in used:
                    pts[group] = pts.get(group, 0.0) + weight
                    tags.append(module)
                    return True
                return False

            # --- trend
            add("ema", "trend", 1.0, side * (c[i] - A["ema_s"][i]) > 0 and side * (A["ema_m"][i] - A["ema_s"][i]) > 0)
            add("supertrend", "trend", 1.0, A["st_dir"][i] == side)
            add("htf", "trend", 1.0, A["htf"][i] == side)

            # --- location (where are we?)
            add("order_block", "location", 1.0, ("ob", side) in hit)
            add("supply_demand", "location", 1.0, ("sd", side) in hit)
            add("fvg", "location", 1.0, ("fvg", side) in hit)

            # support / resistance: a level tested by 2+ swings
            pivots = [px for _, px in highs[-15:]] + [px for _, px in lows[-15:]]
            wick = l[i] if side == 1 else h[i]
            near = [px for px in pivots if abs(wick - px) <= 0.35 * atr]
            add("support_resistance", "location", 1.0, len(near) >= 2 and side * (c[i] - np.mean(near or [0])) > 0)

            # Fibonacci retracement 50%-78.6% (ICT optimal trade entry) of the latest swing leg
            leg_lo, leg_hi = lows[-1][1], highs[-1][1]
            size = leg_hi - leg_lo
            right_order = (highs[-1][0] > lows[-1][0]) if side == 1 else (lows[-1][0] > highs[-1][0])
            if size > 2 * atr and right_order:
                depth = (leg_hi - l[i]) / size if side == 1 else (h[i] - leg_lo) / size
                add("fibonacci", "location", 1.0, 0.5 <= depth <= 0.786)
            eq = (leg_hi + leg_lo) / 2
            add("premium_discount", "location", 0.5, side * (eq - c[i]) > 0)

            # trendlines through the last two swings
            own = lows if side == 1 else highs          # line we bounce from
            opp = highs if side == 1 else lows          # line we break through
            (x1, y1), (x2, y2) = own[-2], own[-1]
            if side * (y2 - y1) > 0:
                line = y2 + (y2 - y1) / (x2 - x1) * (i - x2)
                add("trendline", "location", 0.5, abs(wick - line) <= 0.35 * atr and side * (c[i] - line) > 0)
            tl_break = False
            (x1, y1), (x2, y2) = opp[-2], opp[-1]
            if side * (y1 - y2) > 0:
                slope = (y2 - y1) / (x2 - x1)
                now, prev = y2 + slope * (i - x2), y2 + slope * (i - 1 - x2)
                tl_break = add("trendline", "trigger", 1.0, side * (c[i] - now) > 0 and side * (c[i - 1] - prev) <= 0)

            # --- triggers (why now?)
            add("market_structure", "trigger", 1.0, structure == side)
            swept = add("liquidity_sweep", "trigger", 1.5, i - last_sweep[side] <= 3)
            level = A["don_hi"][i] if side == 1 else A["don_lo"][i]
            breakout = add("breakout", "trigger", 1.5,
                           side * (c[i] - level) > 0 and v[i] > 1.3 * A["vol_avg"][i])
            engulf = side * body > 0 and side * (c[i - 1] - o[i - 1]) < 0 and abs(body) > abs(c[i - 1] - o[i - 1])
            tail = (min(o[i], c[i]) - l[i]) if side == 1 else (h[i] - max(o[i], c[i]))
            candle = add("candle", "trigger", 1.0, engulf or (tail > 0.6 * rng and rng > 0.8 * atr))

            # --- momentum / timing
            add("momentum", "momentum", 0.5, side * (A["macd_hist"][i] - A["macd_hist"][i - 1]) > 0)
            add("momentum", "momentum", 0.5, 40 < A["rsi"][i] < 70 if side == 1 else 30 < A["rsi"][i] < 60)
            add("vwap", "momentum", 0.5, side * (c[i] - A["vwap"][i]) > 0)
            add("killzone", "momentum", 0.5, bool(A["killzone"][i]))

            # caps stop many overlapping indicators from counting the same thing repeatedly
            total = (pts.get("trend", 0) + min(pts.get("location", 0), 3.0)
                     + min(pts.get("trigger", 0), 3.5) + pts.get("momentum", 0))
            (score_l if side == 1 else score_s)[i] = total

            trend_ok = pts.get("trend", 0) >= 2 or "trend" not in pts and {"ema", "supertrend", "htf"} <= used
            pullback = pts.get("location", 0) >= 1 and (swept or candle)
            momentum_break = (breakout or tl_break) and A["adx"][i] >= cfg.min_adx_breakout
            stop_base = (min(l[i - 4:i + 1].min(), lows[-1][1] if lows[-1][1] < c[i] else np.inf) if side == 1
                         else max(h[i - 4:i + 1].max(), highs[-1][1] if highs[-1][1] > c[i] else -np.inf))
            dist = np.clip(side * (c[i] - stop_base) + 0.25 * atr, 1.5 * atr, 4.0 * atr)
            (stop_l if side == 1 else stop_s)[i] = c[i] - side * dist

            if trend_ok and (pullback or momentum_break) and total >= cfg.min_score:
                signal[i] = side
                reason[i] = ("pullback: " if pullback else "breakout: ") + "+".join(dict.fromkeys(tags))

        # 5) register new zones (they can only be used from the next candle on)
        for side, broke, since in ((1, bull_break, hi_idx), (-1, bear_break, lo_idx)):
            if broke:  # order block = last opposite candle before the break of structure
                for j in range(i - 1, max(since - k, i - 30, 0), -1):
                    if side * (c[j] - o[j]) < 0:
                        zones.append(dict(kind="ob", side=side, top=h[j], bot=l[j], born=i))
                        break
        if abs(c[i] - o[i]) > 1.5 * atr and abs(c[i - 1] - o[i - 1]) < 0.6 * atr:   # base then impulse
            zones.append(dict(kind="sd", side=1 if c[i] > o[i] else -1,
                              top=h[i - 1], bot=l[i - 1], born=i))
        if l[i] - h[i - 2] > 0.25 * atr:                                            # fair value gaps
            zones.append(dict(kind="fvg", side=1, top=l[i], bot=h[i - 2], born=i))
        if l[i - 2] - h[i] > 0.25 * atr:
            zones.append(dict(kind="fvg", side=-1, top=l[i - 2], bot=h[i], born=i))

    both = (signal != 0) & (score_l == score_s)
    signal[both] = 0
    d["signal"], d["score_long"], d["score_short"] = signal, score_l, score_s
    d["stop_long"], d["stop_short"], d["reason"] = stop_l, stop_s, reason
    return d


# ---------------------------------------------------------------- backtest
def backtest(d: pd.DataFrame, cfg: Config):
    o, h, l, c = (d[x].to_numpy() for x in ["open", "high", "low", "close"])
    sig, sl_l, sl_s, why = (d[x].to_numpy() for x in ["signal", "stop_long", "stop_short", "reason"])
    st = d.st_dir.to_numpy()
    idx = d.index
    cash, pos, trades = cfg.initial_capital, None, []
    equity = np.empty(len(d))
    next_entry = 0

    def close_position(i, price, tag):
        nonlocal cash, pos, next_entry
        side, qty = pos["side"], pos["qty"]
        fill = price * (1 - side * cfg.slippage)
        fee = fill * qty * cfg.fee
        cash += side * qty * (fill - pos["entry"]) - fee
        pnl = side * qty * (fill - pos["entry"]) - fee - pos["fee"]
        trades.append(dict(entry_time=pos["time"], exit_time=idx[i], side="long" if side == 1 else "short",
                           entry=pos["entry"], exit=fill, qty=qty, stop=pos["initial_stop"],
                           target=pos["target"], pnl=pnl, r_multiple=pnl / pos["risk_cash"],
                           exit_reason=tag, equity_after=cash, setup=pos["setup"]))
        pos, next_entry = None, i + cfg.cooldown

    for i in range(len(d)):
        prev = i - 1
        # exit at this open if the previous close gave a reversal
        if pos and prev >= 0 and sig[prev] == -pos["side"] and st[prev] == -pos["side"]:
            close_position(i, o[i], "reversal")

        # entry at this open from the previous candle's signal
        if pos is None and prev >= 0 and sig[prev] != 0 and i >= next_entry and cash > 0:
            side = int(sig[prev])
            entry = o[i] * (1 + side * cfg.slippage)
            stop = sl_l[prev] if side == 1 else sl_s[prev]
            risk = side * (entry - stop)
            if risk > 0 and side * (o[i] - stop) > 0:
                qty = min(cash * cfg.risk_per_trade / risk, cash * cfg.max_leverage / (entry * (1 + cfg.fee)))
                fee = entry * qty * cfg.fee
                cash -= fee
                pos = dict(side=side, qty=qty, entry=entry, stop=stop, initial_stop=stop, fee=fee,
                           target=entry + side * cfg.reward_risk * risk, risk=risk,
                           risk_cash=risk * qty, time=idx[i], setup=why[prev])

        # intrabar exits; if stop and target are both inside one candle, assume the stop came first
        if pos:
            side = pos["side"]
            worst, best = (l[i], h[i]) if side == 1 else (h[i], l[i])
            if side * (worst - pos["stop"]) <= 0:
                price = o[i] if side * (o[i] - pos["stop"]) < 0 else pos["stop"]   # gaps fill at open
                tag = "breakeven" if pos["stop"] != pos["initial_stop"] else "stop"
                close_position(i, price, tag)
            elif side * (best - pos["target"]) >= 0:
                price = o[i] if side * (o[i] - pos["target"]) > 0 else pos["target"]
                close_position(i, price, "target")
            elif side * (best - pos["entry"]) >= cfg.breakeven_at * pos["risk"]:
                be = pos["entry"] * (1 + side * (cfg.slippage + 2 * cfg.fee))     # takes effect next candle
                if side * (c[i] - be) > 0:
                    pos["stop"] = max(pos["stop"], be) if side == 1 else min(pos["stop"], be)

        if pos and i == len(d) - 1:
            close_position(i, c[i], "end of data")
        equity[i] = cash + (pos["side"] * pos["qty"] * (c[i] - pos["entry"]) if pos else 0)

    return pd.DataFrame(trades), pd.Series(equity, index=idx, name="equity")


# ---------------------------------------------------------------- reporting
def metrics(trades: pd.DataFrame, equity: pd.Series, price: pd.Series, cfg: Config) -> dict:
    final = equity.iloc[-1]
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    daily = equity.resample("1D").last().dropna().pct_change().dropna()
    wins = trades[trades.pnl > 0] if len(trades) else trades
    gross_loss = -trades.pnl[trades.pnl < 0].sum() if len(trades) else 0
    return {
        "Initial capital": f"${cfg.initial_capital:,.2f}",
        "Final equity": f"${final:,.2f}",
        "Total return": f"{final / cfg.initial_capital - 1:+.2%}",
        "CAGR": f"{(max(final, 0) / cfg.initial_capital) ** (1 / years) - 1:+.2%}",
        "Max drawdown": f"{(equity / equity.cummax() - 1).min():.2%}",
        "Sharpe (daily)": f"{daily.mean() / daily.std() * np.sqrt(365) if daily.std() > 0 else 0:.2f}",
        "Trades": len(trades),
        "Win rate": f"{len(wins) / len(trades):.1%}" if len(trades) else "n/a",
        "Profit factor": f"{wins.pnl.sum() / gross_loss:.2f}" if gross_loss > 0 else "n/a",
        "Average R per trade": f"{trades.r_multiple.mean():+.3f}" if len(trades) else "n/a",
        "Buy & hold return": f"{price.iloc[-1] / price.iloc[0] - 1:+.2%}",
        "Buy & hold max drawdown": f"{(price / price.cummax() - 1).min():.2%}",
    }


def print_report(trades, equity, price, cfg):
    print("\n=============== BACKTEST RESULTS ===============")
    print(f"Period: {equity.index[0]:%Y-%m-%d} to {equity.index[-1]:%Y-%m-%d} ({len(equity):,} candles)")
    for key, val in metrics(trades, equity, price, cfg).items():
        print(f"{key:<26}{val:>18}")
    print("\nReturn by year (strategy vs buy & hold):")
    ye = equity.groupby(equity.index.year).last()
    yp = price.groupby(price.index.year).last()
    for y, r, p in zip(ye.index, ye / ye.shift().fillna(cfg.initial_capital) - 1,
                       yp / yp.shift().fillna(price.iloc[0]) - 1):
        print(f"  {y}   {r:+8.2%}   {p:+9.2%}")
    if len(trades):
        print("\nBy direction and setup type:")
        g = trades.groupby(["side", trades.setup.str.split(":").str[0]])
        print(g.agg(trades=("pnl", "size"), pnl=("pnl", "sum"), avg_R=("r_multiple", "mean")).round(3).to_string())


def save_chart(equity, price, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[3, 1])
    a.plot(equity, label="Strategy")
    a.plot(price / price.iloc[0] * cfg.initial_capital, label="Buy & hold", alpha=0.6)
    a.set_yscale("log")
    a.set_ylabel("Equity ($, log scale)")
    a.legend()
    a.grid(alpha=0.3)
    b.fill_between(equity.index, (equity / equity.cummax() - 1) * 100, 0, alpha=0.5)
    b.set_ylabel("Drawdown %")
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def run(df, cfg):
    sig = generate_signals(df, cfg)
    trades, equity = backtest(sig, cfg)
    return sig, trades, equity


def ablation(df, cfg):
    print("\nSwitching off one module at a time:")
    rows = []
    for name in [None] + MODULES:
        c = replace(cfg, disabled=frozenset([name] if name else []))
        _, t, e = run(df, c)
        m = metrics(t, e, df.close, c)
        rows.append((name or "(all modules on)", m["Total return"], m["Max drawdown"], m["Profit factor"], m["Trades"]))
    print(pd.DataFrame(rows, columns=["module removed", "return", "max DD", "PF", "trades"]).to_string(index=False))
    print("Note: choosing modules from this table and re-testing on the same data is overfitting.")


def check_lookahead(df, cfg):
    full = generate_signals(df, cfg)
    for frac in (0.5, 0.75, 0.9):
        m = int(len(df) * frac)
        part = generate_signals(df.iloc[:m], cfg)
        for col in ["signal", "score_long", "score_short", "stop_long", "stop_short"]:
            if not np.allclose(part[col], full[col].iloc[:m], equal_nan=True):
                raise SystemExit(f"LOOK-AHEAD DETECTED in {col} at {frac:.0%} cut")
    print("Look-ahead check passed: past signals do not change when future candles are added.")


def main():
    ap = argparse.ArgumentParser(description="BTC/USD SMC confluence backtester")
    ap.add_argument("csv")
    ap.add_argument("--timeframe", default="4h",
                    help="candle size to trade: 15min, 1h, 4h (default), 1D")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--capital", type=float, default=10_000)
    ap.add_argument("--slippage", type=float, default=0.001)
    ap.add_argument("--fee", type=float, default=0.0)
    ap.add_argument("--risk", type=float, default=0.01)
    ap.add_argument("--min-score", type=float, default=7.0)
    ap.add_argument("--rr", type=float, default=3.0)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--check-lookahead", action="store_true")
    ap.add_argument("--out", default="results", help="prefix for output files")
    a = ap.parse_args()

    cfg = Config(initial_capital=a.capital, slippage=a.slippage, fee=a.fee, risk_per_trade=a.risk,
                 min_score=a.min_score, reward_risk=a.rr, allow_short=not a.long_only)
    df = load_csv(a.csv, a.timeframe)
    if a.start:
        df = df[df.index >= pd.Timestamp(a.start, tz="UTC")]
    if a.end:
        df = df[df.index <= pd.Timestamp(a.end, tz="UTC")]

    if a.check_lookahead:
        check_lookahead(df, cfg)
    sig, trades, equity = run(df, cfg)
    print_report(trades, equity, df.close, cfg)

    trades.to_csv(f"{a.out}_trades.csv", index=False)
    save_chart(equity, df.close, cfg, f"{a.out}_equity.png")
    last = sig.iloc[-1]
    print(f"\nLatest candle {sig.index[-1]}: signal = {['SHORT', 'NONE', 'LONG'][int(last.signal) + 1]}, "
          f"long score {last.score_long:.1f}, short score {last.score_short:.1f}")
    print(f"Saved {a.out}_trades.csv and {a.out}_equity.png")
    if a.ablation:
        ablation(df, cfg)


if __name__ == "__main__":
    main()
