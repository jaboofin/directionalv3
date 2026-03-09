# BTC-Directional

Directional-only trading engine extracted from [BTC-15M-Oracle](https://github.com/jaboofin/directionalbtcv1).

15m + 5m clock-synced directional trading on Polymarket BTC UP/DOWN binary markets.

## What This Does

Every 15 minutes (and optionally every 5 minutes), the bot:

1. **Captures the Chainlink anchor price** at the window boundary
2. **Waits 45 seconds** for BTC to drift from the anchor
3. **Runs the 5-signal strategy** (price_vs_open 70%, RSI, MACD, momentum, EMA)
4. **Executes via Polymarket CLOB** if confidence > threshold and risk checks pass
5. **Resolves** when the window closes — UP if Chainlink close >= open, else DOWN

## Quickstart

```bash
pip install -r requirements.txt

export POLY_PRIVATE_KEY="your_private_key"
export POLY_FUNDER="0xYourFunderFromProfilePage"
export POLY_SIG_TYPE=1

# 15m only
python bot.py --bankroll 100

# 15m + 5m parallel
python bot.py --bankroll 100 --5m

# Fixed number of cycles
python bot.py --bankroll 100 --cycles 10 --5m
```

## CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--bankroll` | 500 | Starting capital in USD |
| `--cycles` | 0 | Max entry windows (0 = run forever) |
| `--5m` | off | Enable parallel 5-minute trading loop |
| `--sync-live-bankroll` | off | Sync bankroll from live Polymarket balance |
| `--live-bankroll-poll-secs` | 60 | Live bankroll sync interval |
| `--strategy-delay` | 45 | Override seconds to wait after anchor capture |

## Project Structure

```
btc-directional/
├── bot.py                    Main orchestrator — 15m + 5m loops, clock sync
├── config/
│   └── settings.py           All parameters — strategy, risk, timing
├── core/
│   ├── polymarket_client.py  CLOB SDK — orders, fees, fill verification
│   ├── risk_manager.py       Kelly sizing, 15m/5m independent budgets
│   └── trade_logger.py       Structured JSONL logging
├── oracles/
│   └── price_feed.py         RTDS stream + Chainlink/Binance/CoinGecko
├── strategies/
│   └── signal_engine.py      Drift-dominant 5-signal strategy
├── logs/                     Runtime logs
└── data/                     Performance snapshots
```

## What Was Removed (vs BTC-15M-Oracle)

- Arbitrage scanner (`core/arb_scanner.py`)
- Hedge engine (`core/edge.py`)
- Market maker (`core/market_maker.py`)
- Late-window conviction trading
- Dashboard server + HTML frontend
- All associated CLI flags and config

Same strategy, same execution, same risk management — just lean.
