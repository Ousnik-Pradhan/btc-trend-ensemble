# BTC/USD Trend Ensemble

A long-only BTC/USD trend-following backtest in Python. Ten daily trend rules vote, and the share voting "up" is the share of the account held in BTC. The rest stays in cash. No leverage, no short selling.

> **Status: research project, not yet traded live.** It beat buy and hold over 2018 to June 2026, but **not** over 2023 to June 2026. This is not financial advice.

![Results summary](images/results_summary.png)

*Slippage 0.1%, no exchange fee. "+973%" is the gap in percentage points (1,364 minus 391).*

## Contents
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Data format](#data-format)
- [Results](#results)
- [Limitations](#limitations)
- [Failed and rejected ideas](#failed-and-rejected-ideas)
- [Project files](#project-files)

## How it works

| Group | A rule votes "up" when |
|---|---|
| 4 price rules | the daily close is above its 50, 100, 150 or 200-day simple average |
| 3 average rules | the 10-day EMA is above the 50-day, 20 above 100, or 50 above 200 |
| 3 breakout rules | the close makes a new 20, 55 or 100-day high of closes; stays up until a new 10, 20 or 50-day low |

- **Position:** 7 of 10 votes means 70% in BTC; 0 votes means all cash.
- **Timing:** decided on the daily close, traded at the next day's open.
- **Rebalancing:** when the vote moves by about 2 or more, or reaches 0 or 10.
- **Costs:** $10,000 starting capital, 0.1% slippage, optional fee.

All ten rules are used together, so no single best past performer had to be picked.

## Installation

You need **Python 3.10 or newer**. Unzip the project, open a terminal in its folder, then follow your system.

### Windows (PowerShell or Command Prompt)
Install Python from [python.org](https://www.python.org/downloads/) and tick "Add python.exe to PATH".
```bat
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python btc_trend_backtest.py data\data.csv
```

### Linux
On Ubuntu or Debian, first run `sudo apt install python3 python3-venv python3-pip`. For a chart window you may also need `python3-tk`.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python btc_trend_backtest.py data/data.csv
```

### macOS
Install Python from [python.org](https://www.python.org/downloads/) or with `brew install python`.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python btc_trend_backtest.py data/data.csv
```

## Usage

The commands below assume the environment is active. On Windows, use `.venv\Scripts\python` in place of `python`.

```bash
python btc_trend_backtest.py data/data.csv                    # default
python btc_trend_backtest.py data/data.csv --fee 0.001        # add 0.1% fee per side
python btc_trend_backtest.py data/data.csv --slippage 0.002   # harsher fills
```

It prints results by period and year, and the BTC share to hold after the latest complete daily close. It writes `trend_equity.csv` and `trend_equity.png`, and opens the chart.

## Data format

A CSV in Binance kline layout. Candles of 4 hours or smaller work.

```
Open time, Open, High, Low, Close, Volume, Close time, Quote asset volume,
Number of trades, Taker buy base asset volume, Taker buy quote asset volume, Ignore
```

The loader cleans two problems found in the included `data/data.csv`, and prints a warning:
- two candles on 6 July 2018 appear twice, one copy near $108,000 instead of about $6,500;
- the last row has no Open time.

The file runs from 2018 to mid-June 2026. Update it before reading anything into the current signal.

## Results

### Without a fee

| Period | Strategy | Buy and hold | Strategy worst drawdown | Buy and hold worst drawdown |
|---|---|---|---|---|
| 2018 to June 2026 | **+1,364%** ($146,372) | +391% | -45% | -81% |
| 2018 to 2022 (design period) | +403% | +21% | -45% | -81% |
| 2023 to June 2026 (check period) | +191% | **+307%** | -24% | -51% |

### With a 0.1% fee per side

![Results by period and year](images/long_only_results.png)

![Equity and drawdown](images/long_only_equity.png)

The strategy's edge comes mostly from sidestepping falls (2018, 2022). It trailed buy and hold in strong rallies (2020, 2023, 2024).

## Limitations

- **Recent years:** 2025 and 2026 (to June) were negative, though smaller losses than buy and hold.
- **Not a clean out-of-sample test:** 2023 onward had already been seen during earlier work, and trend following is known to have suited BTC.
- **Drawdown:** a 45% fall is large.
- **Sharpe** is annualised with 365 days.
- **Not modelled:** taxes, funding, order book depth, exchange outages.
- **Before real money:** paper-trade with the rules unchanged.

## Failed and rejected ideas

Kept here so they are not mistaken for untried ones. **Their code is not part of this project**, apart from the first strategy, whose file also loads the data. All figures use $10,000 and 0.1% slippage.

### 1. Multi-concept SMC/ICT strategy
The first version combined EMAs, Supertrend, support and resistance, order blocks, supply and demand, fair value gaps, Fibonacci, liquidity sweeps, market structure, breakouts, trendlines, RSI, MACD, VWAP and ICT kill zones into a score.

- On `data.csv` (4h): **+34.6%** against about +402% for buy and hold; drawdown -16.5%; 236 trades; profit factor 1.23. With a 0.1% fee, +19.8%.
- 2023 to June 2026: only +1.4%.
- On public Bitstamp data: +2% on 1h candles, +51% on 4h, +13% on daily. The 1h version lost 71% with fees.

It can still be run: `python btc_smc_backtest.py data/data.csv`

### 2. Short selling
The "mirror" version went from 100% long (10 votes) to 100% short (0 votes), with an assumed 10% yearly borrow cost. The figures below include the correction that no trading happens until 200 days of history exist.

| Version | 2018 to 2022 | 2023 to June 2026 | Full period | Worst drawdown |
|---|---|---|---|---|
| Long only | $58,275 | $29,090 | $169,522 | -45% |
| Mirror | $52,836 | $16,855 | $89,405 | -62% |
| Short 50% when 2 or fewer votes up | $45,210 | $21,690 | $98,019 | -55% |
| Short 100% when 2 or fewer votes up | $36,993 | $19,183 | $71,236 | -64% |
| Buy and hold | $12,061 | $40,680 | $49,062 | -81% |

*Long only shows $169,522 here, not $146,372, because this comparison also waited 200 days before trading.*

Shorts lost money overall: late entries and sharp rebounds (such as March to April 2020) outweighed gains in falls. They did help from 16 June to 12 December 2026 on Bitstamp data (+24% against -28% for buy and hold), too short a window to change the conclusion.

![Superseded long and short chart](images/long_short_superseded.png)

*This chart is **superseded**: it was made before the 200-day correction, so its Mirror line (about $107,000) is too high.*

### 3. Vote-based stop loss and confidence votes
Stops trailed the best close by 2 to 4 ATR, wider for stronger votes. Confidence votes scored each rule from 0 to 1 instead of 0 or 1.

| Version (full period) | Long only | Long + short |
|---|---|---|
| 0/1 votes, no stop | **$169,522** | $82,706 |
| 0/1 votes + stop | $83,159 | $89,125 |
| Confidence, no stop | $125,526 | $111,338 |
| Confidence + stop | $31,210 | $56,091 |

*These come from a separate simulator, so long + short differs slightly from the table above.*

Stops cut some drawdowns but roughly halved long-only profit. Confidence votes looked good for long + short on 2018 to 2022, but not from 2023.

![Stop and confidence variants](images/strategy_variants.png)

### 4. Gold (XAUUSD)
The unchanged long-only rules, June 2004 to January 2026: **+442%** ($54,218) against +1,173% for buy and hold; drawdown -31% against -45%. From 2023: +138% against +168%. Gold had fewer deep crashes to sidestep.

## Project files

| File | Purpose |
|---|---|
| `btc_trend_backtest.py` | The strategy and backtest |
| `btc_smc_backtest.py` | Data loader (and the earlier SMC strategy) |
| `requirements.txt` | Python packages |
| `data/data.csv` | BTC candles used for the results |
| `images/` | Charts and result graphics |

No licence file is included. Add one, and check you have the right to share `data.csv`, before publishing.
