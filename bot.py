"""
╔══════════════════════════════════════════════════════════════════════════╗
║  BTC-Directional — Autonomous Polymarket BTC Prediction Bot              ║
║                                                                          ║
║  Clock-synced entries at :59 / :14 / :29 / :44                          ║
║  Live trading via py-clob-client SDK                                     ║
║  BTC 15-minute + 5-minute UP/DOWN binary markets                         ║
║                                                                          ║
║  v1.0 — Directional-only (extracted from BTC-15M-Oracle v2.5)           ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import signal
import sys
import time
import logging
import json
import datetime
import re
from pathlib import Path

from config.settings import BotConfig, MarketDirection
from oracles.price_feed import OracleEngine
from strategies.signal_engine import StrategyEngine
from core.polymarket_client import PolymarketClient
from core.risk_manager import RiskManager
from core.trade_logger import TradeLogger
from core.early_exit import EarlyExitManager, ExitType
from core.regime_filter import RegimeFilter, RegimeState
from core.drawdown_guard import DrawdownGuard, DrawdownConfig as DDConfig, DrawdownTier
from core.position_sizer import PositionSizer, SizerConfig
from core.dashboard_server import DashboardServer, build_dashboard_state

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bot")


class BTCPredictionBot:
    def __init__(self, config: BotConfig, dashboard: bool = False):
        self.config = config
        self.running = False
        self.trade_logger = TradeLogger(config.logging)
        self.oracle = OracleEngine(config)
        self.strategy = StrategyEngine(config.strategy)
        self.polymarket = PolymarketClient(config)
        self.risk_manager = RiskManager(config.risk, capital=config.bankroll)
        self.dashboard = DashboardServer() if dashboard else None
        self._cycle_count = 0
        self._start_time = 0
        self._traded_this_window = False
        self._last_consensus = None
        self._last_anchor = None
        self._last_decision = None
        self._last_live_bankroll_sync = 0.0
        self._last_live_bankroll_value = None
        self._directional_interval_mins = int(config.polymarket.market_interval_minutes or 15)
        self._last_interval_refresh = 0.0

        # Wire 5m budget limits into risk manager
        if hasattr(config, 'active_5m'):
            self.risk_manager.fivem_budget_pct = config.active_5m.budget_pct
            self.risk_manager.fivem_max_daily_trades = config.active_5m.max_daily_trades
            self.risk_manager.fivem_max_trade_usd = config.active_5m.max_trade_size_usd
            self.risk_manager.fivem_max_daily_loss_pct = config.active_5m.max_daily_loss_pct
            self.risk_manager.fivem_max_consecutive_losses = config.active_5m.max_consecutive_losses
            self.risk_manager.fivem_cooldown_mins = config.active_5m.loss_streak_cooldown_mins

        # ── 5m loop state ──
        self._5m_traded_this_window = False
        self._5m_cycle_count = 0
        self._5m_last_anchor_price = None
        self._5m_trade_ids: set = set()  # Track 5m trade IDs for PnL routing

        # ── Early Exit (TP/SL/Trail) ──
        if hasattr(config, 'early_exit') and config.early_exit.enabled:
            self.early_exit = EarlyExitManager(config.early_exit)
            logger.info(
                f"Early exit system initialized "
                f"({'DRY RUN' if config.early_exit.dry_run else 'LIVE'})"
            )
        else:
            self.early_exit = None

        # ── Regime Filter (TARB M1) ──
        if config.regime.enabled:
            from core.regime_filter import RegimeFilter as RF, RegimeState as RS
            self.regime_filter = RF(config.regime)
            logger.info("[REGIME] Regime filter initialized")
        else:
            self.regime_filter = None
        self._last_regime = RegimeState.UNKNOWN

        # ── Drawdown Guard (TARB M3) ──
        self._acknowledge_drawdown = getattr(config, '_acknowledge_drawdown', False)
        if config.drawdown.enabled:
            self.drawdown_guard = DrawdownGuard(
                config=DDConfig(
                    yellow_threshold=config.drawdown.yellow_threshold,
                    orange_threshold=config.drawdown.orange_threshold,
                    red_threshold=config.drawdown.red_threshold,
                    yellow_size_mult=config.drawdown.yellow_size_mult,
                    orange_size_mult=config.drawdown.orange_size_mult,
                    orange_min_confidence=config.drawdown.orange_min_confidence,
                    yellow_recovery=config.drawdown.yellow_recovery,
                    orange_recovery=config.drawdown.orange_recovery,
                    hwm_state_path=config.drawdown.hwm_state_path,
                    halted_file_path=config.drawdown.halted_file_path,
                ),
                initial_bankroll=config.bankroll,
                acknowledge_drawdown=self._acknowledge_drawdown,
            )
            if self.drawdown_guard.is_halted():
                logger.critical(
                    "[RED] DRAWDOWN GUARD: Trading is HALTED. "
                    "Use --acknowledge-drawdown to resume."
                )
            else:
                status = self.drawdown_guard.get_status()
                logger.info(
                    f"[DRAWDOWN] Guard initialized -- tier={status['tier']}, "
                    f"HWM=${status['high_water_mark']:.2f}, "
                    f"drawdown={status['drawdown_pct']:.1f}%"
                )
        else:
            self.drawdown_guard = None

        # ── Position Sizer (TARB M4) ──
        if config.sizer.enabled:
            self.position_sizer = PositionSizer(SizerConfig(
                per_market_budget_pct=config.sizer.per_market_budget_pct,
                small_bankroll_budget_pct=config.sizer.small_bankroll_budget_pct,
                small_bankroll_cap=config.sizer.small_bankroll_cap,
                mid_bankroll_cap=config.sizer.mid_bankroll_cap,
                min_order_usd=config.sizer.min_order_usd,
                max_order_usd=config.sizer.max_order_usd,
            ))
            logger.info("[SIZER] Position sizer initialized (confidence-scaled + bankroll-tiered)")
        else:
            self.position_sizer = None

    # ── Trading Cycle ───────────────────────────────────────────

    async def _sync_live_bankroll_if_enabled(self, force: bool = False):
        if not self.config.polymarket.sync_live_bankroll:
            return

        now = time.time()
        poll_secs = max(5, int(self.config.polymarket.live_bankroll_poll_secs))
        if not force and (now - self._last_live_bankroll_sync) < poll_secs:
            return

        live_balance = await self.polymarket.get_available_balance_usd()
        self._last_live_bankroll_sync = now

        if live_balance is None:
            return

        self._last_live_bankroll_value = round(float(live_balance), 2)
        self.risk_manager.capital = self._last_live_bankroll_value
        logger.info(f"Synced live bankroll: ${self._last_live_bankroll_value:.2f}")

    async def _trading_cycle(self):
        self._cycle_count += 1

        try:
            # ─────────────────────────────────────────────────────
            # PHASE 1: Capture window anchor (at the boundary)
            # ─────────────────────────────────────────────────────
            anchor = await self.oracle.capture_window_open(window_minutes=self._directional_interval_mins)
            open_price = anchor.open_price if anchor else None
            self._last_anchor = anchor

            # ─────────────────────────────────────────────────────
            # PHASE 2: Wait for BTC to drift (strategy_delay_secs)
            # ─────────────────────────────────────────────────────
            delay = getattr(self.config, 'strategy_delay_secs', 0)
            if delay > 0 and open_price:
                logger.info(f"📌 Anchor: ${open_price:,.2f} — waiting {delay}s for price drift...")
                await asyncio.sleep(delay)

            # ─────────────────────────────────────────────────────
            # PHASE 3: Fresh price + strategy (after the delay)
            # ─────────────────────────────────────────────────────
            consensus = await self.oracle.get_price()
            self._last_consensus = consensus
            self.trade_logger.log_oracle({
                "price": consensus.price, "chainlink": consensus.chainlink_price,
                "sources": consensus.sources, "spread_pct": consensus.spread_pct,
                "window_open": open_price,
            })

            # 3. Candles
            candles = await self.oracle.get_candles(f"{self._directional_interval_mins}m", limit=100)
            if len(candles) < 30:
                logger.warning(f"Only {len(candles)} candles — skipping")
                return

            # 3b. Regime filter — block entry during CHOPPY markets
            if self.regime_filter:
                self.regime_filter.update_baseline_from_candles(candles)
                regime = self.regime_filter.classify_from_candles(candles)
                self._last_regime = regime
                if regime == RegimeState.CHOPPY:
                    logger.info(f"Cycle {self._cycle_count}: HOLD — regime=CHOPPY")
                    return

            # 4. Strategy (anchored to window open price)
            # ── Fetch dynamic fee estimate for edge filtering ──
            market_fee_pct = None
            try:
                market_fee_pct = self.polymarket._fee_fallback_pct * 4.0 * 0.5 * 0.5
                if self.polymarket._active_markets:
                    first_market = next(iter(self.polymarket._active_markets.values()), None)
                    if first_market:
                        token_id = first_market.token_id_up
                        fetched = await self.polymarket.get_fee_pct_for_price(token_id, first_market.price_up)
                        if fetched is not None:
                            market_fee_pct = fetched
            except Exception:
                pass  # Fall back to None → signal_engine uses 1.56% default

            decision = self.strategy.analyze(candles, consensus.price, open_price=open_price, fee_pct=market_fee_pct)
            self._last_decision = decision
            self.trade_logger.log_strategy({
                "direction": decision.direction.value,
                "confidence": decision.confidence,
                "should_trade": decision.should_trade,
                "drift_pct": decision.drift_pct,
                "open_price": open_price,
                "fee_pct": market_fee_pct,
                "signals": {s.name: {"dir": s.direction.value, "str": round(s.strength, 3)} for s in decision.signals},
                "btc_price": consensus.price,
            })

            if not decision.should_trade:
                logger.info(f"Cycle {self._cycle_count}: HOLD — {decision.reason}")
                return

            # 4b. Regime UNKNOWN override — need high conviction to trade
            if self.regime_filter and self._last_regime == RegimeState.UNKNOWN:
                if decision.confidence < self.config.regime.regime_override_conviction:
                    logger.info(
                        f"Cycle {self._cycle_count}: HOLD — regime=UNKNOWN, "
                        f"confidence {decision.confidence:.3f} < override {self.config.regime.regime_override_conviction}"
                    )
                    return
                else:
                    logger.info(
                        f"Cycle {self._cycle_count}: regime=UNKNOWN but confidence "
                        f"{decision.confidence:.3f} >= override — proceeding"
                    )

            # 5. Live bankroll sync + risk
            await self._sync_live_bankroll_if_enabled()

            # 5.1 Drawdown Guard (M3) — halt check + confidence floor
            if self.drawdown_guard:
                if self.drawdown_guard.is_halted():
                    logger.info(f"Cycle {self._cycle_count}: HALTED — drawdown RED tier")
                    return
                min_conf = self.drawdown_guard.get_min_confidence()
                if min_conf > 0 and decision.confidence < min_conf:
                    logger.info(
                        f"Cycle {self._cycle_count}: BLOCKED — confidence {decision.confidence:.2f} "
                        f"< drawdown floor {min_conf}"
                    )
                    return

            can_trade, reason = self.risk_manager.can_trade()
            if not can_trade:
                logger.info(f"Cycle {self._cycle_count}: BLOCKED — {reason}")
                return

            # 6. Markets — discover then filter to CURRENT window only
            markets = await self.polymarket.discover_markets()
            tradeable = [m for m in markets if m.is_tradeable and m.liquidity >= self.config.polymarket.min_liquidity_usd]

            if not markets:
                logger.info(f"Cycle {self._cycle_count}: No directional markets discovered")
                return
            if not tradeable:
                logger.info(
                    f"Cycle {self._cycle_count}: {len(markets)} markets discovered but none met liquidity "
                    f"threshold ${self.config.polymarket.min_liquidity_usd:.2f}"
                )
                return

            # Filter to current window — prevents trading future windows
            tradeable = self.polymarket.filter_current_window(tradeable, self._directional_interval_mins)
            if not tradeable:
                logger.info(f"Cycle {self._cycle_count}: No markets for current {self._directional_interval_mins}m window")
                return

            market = max(tradeable, key=lambda m: m.liquidity)

            # 7. Execute directional trade
            direction = decision.direction.value
            # Position sizing: M4 sizer if available, else flat Kelly fallback
            if self.position_sizer:
                dd_mult = self.drawdown_guard.get_size_multiplier() if self.drawdown_guard else 1.0
                size = self.position_sizer.compute_size(
                    confidence=decision.confidence,
                    bankroll=self.risk_manager.capital,
                    drawdown_mult=dd_mult,
                )
            else:
                size = self.risk_manager.calculate_position_size(decision.confidence)
                if self.drawdown_guard:
                    size = round(size * self.drawdown_guard.get_size_multiplier(), 2)
            if size <= 0:
                return

            trade = await self.polymarket.place_order(
                market=market, direction=direction, size_usd=size,
                oracle_price=consensus.price, confidence=decision.confidence,
            )

            if trade:
                self.trade_logger.log_trade({
                    "type": "directional_15m",
                    "trade_id": trade.trade_id, "direction": trade.direction,
                    "size_usd": trade.size_usd, "confidence": trade.confidence,
                    "oracle_price": trade.oracle_price_at_entry,
                    "order_id": trade.order_id,
                    "market": market.question[:80],
                })

                # ── Register with early exit system ──
                if self.early_exit:
                    try:
                        token_id = market.token_id_up if direction == "up" else market.token_id_down
                        close_ts = self._parse_market_close_ts(market)
                        self.early_exit.register_position(
                            trade_id=trade.trade_id,
                            token_id=token_id,
                            entry_price=trade.entry_price,
                            conviction=decision.confidence,
                            size_usd=trade.size_usd,
                            market_close_ts=close_ts,
                        )
                    except Exception as e:
                        logger.warning(f"Early exit registration failed: {e}")

            # 8. Resolutions — route 5m PnL to separate tracker
            resolved = await self.polymarket.check_resolutions()
            for r in resolved:
                is_5m = r.trade_id in self._5m_trade_ids
                if is_5m:
                    self.risk_manager.record_5m_trade(0, pnl=r.pnl)
                    self._5m_trade_ids.discard(r.trade_id)
                else:
                    self.risk_manager.record_trade(r.pnl)
                self.trade_logger.log_resolution({"trade_id": r.trade_id, "outcome": r.outcome, "pnl": r.pnl})
                # Clean up early exit tracking (resolved = no longer needs monitoring)
                if self.early_exit:
                    self.early_exit.remove_position(r.trade_id)

            # 8.5 Update Drawdown Guard with current bankroll
            if self.drawdown_guard and resolved:
                self.drawdown_guard.update_bankroll(self.risk_manager.capital)

            # 9. Status
            stats = self.polymarket.get_stats()
            self.trade_logger.save_performance({
                "cycle": self._cycle_count, "btc_price": consensus.price,
                **stats, **self.risk_manager.get_status(),
            })

            logger.info(
                f"Cycle {self._cycle_count} | BTC=${consensus.price:,.2f} | "
                f"{direction.upper()} conf={decision.confidence:.2f} | "
                f"W/R={stats.get('win_rate', 0):.0f}%"
            )

        except Exception as e:
            logger.error(f"Cycle {self._cycle_count} error: {e}", exc_info=True)

        finally:
            await self._refresh_dashboard()

    # ── 5-Minute Parallel Loop ───────────────────────────────────

    def _next_5m_boundary(self) -> float:
        """Next 5-minute boundary timestamp."""
        now = time.time()
        dt = datetime.datetime.fromtimestamp(now)
        next_min = ((dt.minute // 5) + 1) * 5
        if next_min >= 60:
            b = dt.replace(minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
        else:
            b = dt.replace(minute=next_min, second=0, microsecond=0)
        return b.timestamp()

    def _is_in_5m_entry_window(self) -> bool:
        """Check if we're in the entry window for a 5m boundary."""
        cfg = self.config.active_5m
        secs_until = self._next_5m_boundary() - cfg.entry_lead_secs - time.time()
        return -cfg.entry_window_secs <= secs_until <= 0

    def _is_also_15m_boundary(self) -> bool:
        """Check if the next 5m boundary is also a 15m boundary (avoid double-trading)."""
        boundary = self._next_5m_boundary()
        dt = datetime.datetime.fromtimestamp(boundary)
        return dt.minute % 15 == 0

    async def _5m_trading_cycle(self):
        """Execute a single 5m directional trade — mirrors _trading_cycle but with 5m params."""
        self._5m_cycle_count += 1
        cfg = self.config.active_5m

        try:
            # 1. Capture 5m anchor
            anchor = await self.oracle.capture_window_open(window_minutes=5)
            open_price = anchor.open_price if anchor else None
            self._5m_last_anchor_price = open_price

            # 2. Shorter strategy delay for 5m
            delay = cfg.strategy_delay_secs
            if delay > 0 and open_price:
                logger.info(f"📌 [5m] Anchor: ${open_price:,.2f} — waiting {delay}s...")
                await asyncio.sleep(delay)

            # 3. Fresh price + strategy
            consensus = await self.oracle.get_price()
            if not consensus or not consensus.price:
                logger.warning("[5m] No oracle price — skipping")
                return

            candles = await self.oracle.get_candles("5m", limit=100)
            if len(candles) < 30:
                logger.warning(f"[5m] Only {len(candles)} candles — skipping")
                return

            # Regime filter — block CHOPPY
            if self.regime_filter:
                self.regime_filter.update_baseline_from_candles(candles)
                regime = self.regime_filter.classify_from_candles(candles)
                self._last_regime = regime
                if regime == RegimeState.CHOPPY:
                    logger.info(f"[5m] Cycle {self._5m_cycle_count}: HOLD — regime=CHOPPY")
                    return

            # Fee estimate
            market_fee_pct = None
            try:
                if self.polymarket._active_markets:
                    first_market = next(iter(self.polymarket._active_markets.values()), None)
                    if first_market:
                        token_id = first_market.token_id_up
                        fetched = await self.polymarket.get_fee_pct_for_price(token_id, first_market.price_up)
                        if fetched is not None:
                            market_fee_pct = fetched
            except Exception:
                pass

            # Build 5m-tuned indicator overrides from Active5mConfig
            _5m_overrides = {
                "rsi_period": cfg.rsi_period,
                "macd_fast": cfg.macd_fast,
                "macd_slow": cfg.macd_slow,
                "macd_signal": cfg.macd_signal,
                "ema_fast": cfg.ema_fast,
                "ema_slow": cfg.ema_slow,
                "momentum_lookback": cfg.momentum_lookback,
                "weight_price_vs_open": cfg.weight_price_vs_open,
            }

            decision = self.strategy.analyze(candles, consensus.price, open_price=open_price,
                                             fee_pct=market_fee_pct, timeframe_overrides=_5m_overrides)

            if not decision.should_trade:
                logger.info(f"[5m] Cycle {self._5m_cycle_count}: HOLD — {decision.reason}")
                return

            # Regime UNKNOWN override for 5m
            if self.regime_filter and self._last_regime == RegimeState.UNKNOWN:
                if decision.confidence < self.config.regime.regime_override_conviction:
                    logger.info(
                        f"[5m] Cycle {self._5m_cycle_count}: HOLD — regime=UNKNOWN, "
                        f"confidence {decision.confidence:.3f} < override"
                    )
                    return

            # 4.0 Drawdown Guard (M3) — same check as 15m
            if self.drawdown_guard:
                if self.drawdown_guard.is_halted():
                    logger.info(f"[5m] Cycle {self._5m_cycle_count}: HALTED — drawdown RED tier")
                    return
                min_conf = self.drawdown_guard.get_min_confidence()
                if min_conf > 0 and decision.confidence < min_conf:
                    logger.info(
                        f"[5m] Cycle {self._5m_cycle_count}: BLOCKED — confidence "
                        f"{decision.confidence:.2f} < drawdown floor {min_conf}"
                    )
                    return

            # 4. Risk check (separate 5m budget)
            can_trade, reason = self.risk_manager.can_trade_5m()
            if not can_trade:
                logger.info(f"[5m] Cycle {self._5m_cycle_count}: BLOCKED — {reason}")
                return

            # 5. Discover + filter to current 5m window
            markets = await self.polymarket.discover_markets()
            tradeable = [m for m in markets if m.is_tradeable and m.liquidity >= self.config.polymarket.min_liquidity_usd]
            tradeable = self.polymarket.filter_current_window(tradeable, 5)
            if not tradeable:
                logger.info(f"[5m] Cycle {self._5m_cycle_count}: No markets for current 5m window")
                return

            market = max(tradeable, key=lambda m: m.liquidity)

            # 6. Size + execute
            if self.position_sizer:
                dd_mult = self.drawdown_guard.get_size_multiplier() if self.drawdown_guard else 1.0
                size = self.position_sizer.compute_size(
                    confidence=decision.confidence,
                    bankroll=self.risk_manager.capital,
                    drawdown_mult=dd_mult,
                )
            else:
                size = self.risk_manager.calculate_5m_size(decision.confidence)
                if self.drawdown_guard:
                    size = round(size * self.drawdown_guard.get_size_multiplier(), 2)
            if size <= 0:
                return

            direction = decision.direction.value
            trade = await self.polymarket.place_order(
                market=market, direction=direction, size_usd=size,
                oracle_price=consensus.price, confidence=decision.confidence,
            )

            if trade:
                self._5m_trade_ids.add(trade.trade_id)
                self.risk_manager.record_5m_trade(size)
                self.trade_logger.log_trade({
                    "type": "directional_5m",
                    "trade_id": trade.trade_id, "direction": trade.direction,
                    "size_usd": trade.size_usd, "confidence": trade.confidence,
                    "oracle_price": trade.oracle_price_at_entry,
                    "order_id": trade.order_id,
                    "market": market.question[:80],
                })

                # ── Register with early exit system ──
                if self.early_exit:
                    try:
                        token_id = market.token_id_up if direction == "up" else market.token_id_down
                        close_ts = self._parse_market_close_ts(market)
                        self.early_exit.register_position(
                            trade_id=trade.trade_id,
                            token_id=token_id,
                            entry_price=trade.entry_price,
                            conviction=decision.confidence,
                            size_usd=trade.size_usd,
                            market_close_ts=close_ts,
                        )
                    except Exception as e:
                        logger.warning(f"[5m] Early exit registration failed: {e}")

                logger.info(
                    f"⏱️ [5m] {direction.upper()} | ${size:.2f} @ conf={decision.confidence:.2f} | "
                    f"BTC=${consensus.price:,.2f}"
                )
                await self._refresh_dashboard()

        except Exception as e:
            logger.error(f"[5m] Cycle {self._5m_cycle_count} error: {e}", exc_info=True)

    async def _5m_loop(self):
        """Independent 5m trading loop — runs as async task alongside 15m loop."""
        logger.info("⏱️ [5m] Parallel trading loop started")

        while self.running:
            try:
                # Check resolutions every tick — 5m trades resolve fast
                try:
                    resolved = await self.polymarket.check_resolutions()
                    for r in resolved:
                        is_5m = r.trade_id in self._5m_trade_ids
                        if is_5m:
                            self.risk_manager.record_5m_trade(0, pnl=r.pnl)
                            self._5m_trade_ids.discard(r.trade_id)
                        else:
                            self.risk_manager.record_trade(r.pnl)
                        self.trade_logger.log_resolution({"trade_id": r.trade_id, "outcome": r.outcome, "pnl": r.pnl})
                        # Clean up early exit tracking
                        if self.early_exit:
                            self.early_exit.remove_position(r.trade_id)
                    if resolved:
                        if self.drawdown_guard:
                            self.drawdown_guard.update_bankroll(self.risk_manager.capital)
                        await self._refresh_dashboard()
                except Exception:
                    pass

                if self._is_in_5m_entry_window():
                    # Skip if this is also a 15m boundary — let the main loop handle it
                    if self._is_also_15m_boundary():
                        if not self._5m_traded_this_window:
                            logger.debug("[5m] Skipping — 15m boundary (main loop handles)")
                            self._5m_traded_this_window = True
                    elif not self._5m_traded_this_window:
                        boundary = datetime.datetime.fromtimestamp(self._next_5m_boundary())
                        logger.info(f"⏱️ [5m] ENTRY — targeting {boundary.strftime('%H:%M')}")
                        await self._5m_trading_cycle()
                        self._5m_traded_this_window = True
                else:
                    # Reset when approaching next 5m entry window
                    cfg = self.config.active_5m
                    secs_until = self._next_5m_boundary() - cfg.entry_lead_secs - time.time()
                    if secs_until > 0 and secs_until < cfg.entry_lead_secs:
                        self._5m_traded_this_window = False

            except Exception as e:
                logger.error(f"[5m] Loop error: {e}", exc_info=True)

            await asyncio.sleep(self.config.sleep_poll_secs)

        logger.info("⏱️ [5m] Parallel trading loop stopped")

    # ── Early Exit Loop ──────────────────────────────────────────

    @staticmethod
    def _parse_market_close_ts(market) -> float:
        """Extract market close timestamp from end_date field."""
        end_date = getattr(market, "end_date", "")
        if not end_date:
            # Fallback: assume 15 minutes from now
            return time.time() + 900
        try:
            import datetime as _dt
            return _dt.datetime.fromisoformat(end_date.replace("Z", "+00:00")).timestamp()
        except Exception:
            return time.time() + 900

    async def _early_exit_loop(self):
        """
        Independent poll loop for early exit system.
        Checks CLOB bid prices for all tracked positions every poll_interval_secs.
        Executes sells (or logs dry-run) when TP/SL/trail thresholds are hit.
        """
        cfg = self.config.early_exit
        logger.info(
            f"🚪 Early exit loop started "
            f"({'DRY RUN' if cfg.dry_run else 'LIVE'}, "
            f"poll={cfg.poll_interval_secs}s)"
        )

        while self.running:
            try:
                tracked = self.early_exit.get_tracked()
                if not tracked:
                    await asyncio.sleep(cfg.poll_interval_secs)
                    continue

                for trade_id, pos in tracked.items():
                    try:
                        # Fetch current CLOB best bid for this position's token
                        bid_info = self.polymarket.get_best_bid(pos.token_id)
                        if not bid_info or bid_info["price"] <= 0:
                            continue

                        current_bid = bid_info["price"]

                        # Store bid on position for dashboard broadcasting
                        pos._live_bid = current_bid

                        # Check exit conditions (TP → SL → Trail priority)
                        signal = self.early_exit.check_position(trade_id, current_bid)
                        if not signal:
                            continue

                        # ── Exit triggered ──
                        exit_label = signal.exit_type.value.upper()

                        if cfg.dry_run:
                            # Log what would happen but don't sell
                            logger.info(
                                f"🚪 [DRY RUN] {exit_label} would fire for {trade_id}: "
                                f"entry=${signal.entry_price:.4f} → bid=${signal.current_bid:.4f} | "
                                f"net/share=${signal.net_pnl_per_share:+.4f} | "
                                f"held {signal.hold_duration_secs:.0f}s | "
                                f"{signal.reason}"
                            )
                            continue

                        # ── Execute sell ──
                        logger.info(
                            f"🚪 {exit_label} triggered for {trade_id}: "
                            f"entry=${signal.entry_price:.4f} → bid=${signal.current_bid:.4f} | "
                            f"{signal.reason}"
                        )

                        shares = pos.shares_estimate
                        sell_result = await self.polymarket.sell_shares(
                            token_id=pos.token_id,
                            shares=shares,
                            min_price=0.0,  # SL sells at any price
                            reason=signal.exit_type.value,
                        )

                        if sell_result:
                            # ── Successful sell ──
                            exit_price = sell_result["exit_price"]
                            self.early_exit.mark_exited(trade_id, signal.exit_type, exit_price)

                            # Compute actual P&L and update risk manager
                            from core.early_exit import compute_round_trip_fee
                            gross = exit_price - pos.entry_price
                            fees = compute_round_trip_fee(pos.entry_price, exit_price)
                            net_per_share = gross - fees
                            net_pnl = net_per_share * shares

                            # Route P&L to correct risk budget
                            is_5m = trade_id in self._5m_trade_ids
                            if is_5m:
                                self.risk_manager.record_5m_trade(0, pnl=net_pnl)
                                self._5m_trade_ids.discard(trade_id)
                            else:
                                self.risk_manager.record_trade(net_pnl)

                            # Update drawdown guard
                            if self.drawdown_guard:
                                self.drawdown_guard.update_bankroll(self.risk_manager.capital)

                            # Log the exit trade
                            self.trade_logger.log_trade({
                                "type": f"early_exit_{signal.exit_type.value}",
                                "trade_id": trade_id,
                                "entry_price": pos.entry_price,
                                "exit_price": exit_price,
                                "shares": round(shares, 2),
                                "gross_pnl": round(gross * shares, 4),
                                "fees": round(fees * shares, 4),
                                "net_pnl": round(net_pnl, 4),
                                "hold_secs": round(pos.hold_duration_secs, 0),
                                "conviction": pos.conviction,
                                "peak_price": pos.trail_peak if pos.trail_active else None,
                                "order_id": sell_result.get("order_id", ""),
                                "verified": sell_result.get("verified", False),
                            })

                            # Remove from polymarket trade records so resolution
                            # doesn't double-count this position
                            self._remove_trade_record(trade_id)

                            logger.info(
                                f"🚪 ✅ {exit_label} executed: {trade_id} | "
                                f"${pos.entry_price:.4f} → ${exit_price:.4f} | "
                                f"net=${net_pnl:+.2f} | held {pos.hold_duration_secs:.0f}s"
                            )

                            # Dashboard: broadcast exit event + refresh state
                            if self.dashboard and self.dashboard.is_running:
                                try:
                                    await self.dashboard.broadcast({
                                        "type": "early_exit_event",
                                        "exit_type": signal.exit_type.value,
                                        "trade_id": trade_id,
                                        "entry_price": pos.entry_price,
                                        "exit_price": exit_price,
                                        "net_pnl": round(net_pnl, 4),
                                        "hold_secs": round(pos.hold_duration_secs, 0),
                                        "timestamp": time.time(),
                                    })
                                except Exception:
                                    pass
                            await self._refresh_dashboard()
                        else:
                            # Sell failed — position falls through to resolution
                            logger.warning(
                                f"🚪 {exit_label} sell FAILED for {trade_id} — "
                                f"falling through to resolution"
                            )

                    except Exception as e:
                        logger.error(f"Early exit check error for {trade_id}: {e}", exc_info=True)

                # ── Broadcast live bids to dashboard every tick ──
                if self.dashboard and self.dashboard.is_running and self.dashboard.client_count > 0:
                    try:
                        bid_data = {}
                        for tid, pos in tracked.items():
                            bid = getattr(pos, '_live_bid', None)
                            if bid and bid > 0:
                                bid_data[tid] = {
                                    "bid": round(bid, 4),
                                    "entry": pos.entry_price,
                                    "tp": pos.tp_price,
                                    "sl": pos.sl_price,
                                    "trail_active": pos.trail_active,
                                    "trail_peak": round(pos.trail_peak, 4) if pos.trail_active else None,
                                    "trail_trigger": round(pos.trail_trigger_price, 4) if pos.trail_active else None,
                                    "time_remaining": round(pos.time_remaining_secs, 0),
                                    "conviction": pos.conviction,
                                    "size_usd": pos.size_usd,
                                }
                        if bid_data:
                            await self.dashboard.broadcast({
                                "type": "position_bids",
                                "timestamp": time.time(),
                                "positions": bid_data,
                            })
                    except Exception:
                        pass

            except Exception as e:
                logger.error(f"Early exit loop error: {e}", exc_info=True)

            await asyncio.sleep(cfg.poll_interval_secs)

        logger.info("🚪 Early exit loop stopped")

    def _remove_trade_record(self, trade_id: str):
        """
        Remove a trade from polymarket's _trade_records after early exit sell.
        Prevents resolution from double-counting a position we already sold.
        """
        self.polymarket._trade_records = [
            r for r in self.polymarket._trade_records if r.trade_id != trade_id
        ]

    # ── Dashboard Live Updates ──────────────────────────────────

    async def _refresh_dashboard(self):
        """Re-broadcast full state so dashboard updates immediately."""
        if not self.dashboard or not self.dashboard.is_running:
            return
        try:
            state = build_dashboard_state(
                cycle=self._cycle_count,
                consensus=self._last_consensus,
                anchor=self._last_anchor,
                decision=self._last_decision,
                risk_manager=self.risk_manager,
                polymarket_client=self.polymarket,
                config=self.config,
                early_exit_manager=self.early_exit,
                regime_filter=self.regime_filter,
                last_regime=self._last_regime,
                drawdown_guard=self.drawdown_guard,
                position_sizer=self.position_sizer,
            )
            await self.dashboard.broadcast(state)
        except Exception:
            pass

    async def _price_push_loop(self):
        """Push live BTC price to dashboard every 2 seconds between cycles."""
        while self.running:
            try:
                if self.dashboard and self.dashboard.is_running and self.dashboard.client_count > 0:
                    cl_price = 0
                    bn_price = 0
                    cl_pp = getattr(self.oracle, '_rtds_chainlink_latest', None)
                    bn_pp = getattr(self.oracle, '_rtds_binance_latest', None)
                    if cl_pp and hasattr(cl_pp, 'price'):
                        cl_price = cl_pp.price or 0
                    if bn_pp and hasattr(bn_pp, 'price'):
                        bn_price = bn_pp.price or 0
                    if cl_price == 0 and bn_price == 0 and self._last_consensus:
                        cl_price = getattr(self._last_consensus, 'price', 0)
                    if cl_price or bn_price:
                        msg = {
                            "type": "price_tick",
                            "price": cl_price or bn_price,
                            "chainlink": cl_price,
                            "binance": bn_price,
                            "timestamp": time.time(),
                        }
                        await self.dashboard.broadcast(msg)
            except Exception:
                pass
            await asyncio.sleep(2)

    async def _state_push_loop(self):
        """Broadcast full dashboard state every 5 seconds so all stats stay live."""
        while self.running:
            try:
                if self.dashboard and self.dashboard.is_running and self.dashboard.client_count > 0:
                    await self._refresh_dashboard()
            except Exception:
                pass
            await asyncio.sleep(5)

    # ── Clock Sync ──────────────────────────────────────────────

    def _next_boundary(self) -> float:
        now = time.time()
        dt = datetime.datetime.fromtimestamp(now)
        interval = max(1, int(self._directional_interval_mins))
        next_min = ((dt.minute // interval) + 1) * interval
        if next_min >= 60:
            b = dt.replace(minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
        else:
            b = dt.replace(minute=next_min, second=0, microsecond=0)
        return b.timestamp()

    def _seconds_until_entry(self) -> float:
        return self._next_boundary() - self.config.entry_lead_secs - time.time()

    def _is_in_entry_window(self) -> bool:
        secs = self._seconds_until_entry()
        return -self.config.entry_window_secs <= secs <= 0

    def _format_next_entry(self) -> str:
        entry_ts = self._next_boundary() - self.config.entry_lead_secs
        entry_dt = datetime.datetime.fromtimestamp(entry_ts)
        boundary_dt = datetime.datetime.fromtimestamp(self._next_boundary())
        return f"{entry_dt.strftime('%H:%M:%S')} (→ {boundary_dt.strftime('%H:%M')})"

    def _infer_market_interval_minutes(self, market) -> int | None:
        slug = (getattr(market, "slug", "") or "").lower()
        m = re.search(r"btc-updown-(\d+)(m|h)-", slug)
        if m:
            qty = int(m.group(1))
            unit = m.group(2)
            return qty * (60 if unit == "h" else 1)

        text = f"{getattr(market, 'question', '')} {getattr(market, 'slug', '')}".lower()
        if any(k in text for k in ["5-min", "5 min", "5m", "5-minute"]):
            return 5
        if any(k in text for k in ["15-min", "15 min", "15m", "15-minute"]):
            return 15
        return None

    async def _refresh_directional_interval(self, force: bool = False):
        # When 5m parallel loop is active, lock main loop to 15m only
        if hasattr(self.config, 'active_5m') and self.config.active_5m.enabled:
            self._directional_interval_mins = 15
            return

        now = time.time()
        if not force and (now - self._last_interval_refresh) < 45:
            return
        self._last_interval_refresh = now

        markets = await self.polymarket.discover_markets()
        tradeable = [m for m in markets if m.is_tradeable and m.liquidity >= self.config.polymarket.min_liquidity_usd]
        if not tradeable:
            return

        intervals = {self._infer_market_interval_minutes(m) for m in tradeable}
        intervals.discard(None)
        if not intervals:
            return

        target = 15 if 15 in intervals else (5 if 5 in intervals else min(intervals))
        if target != self._directional_interval_mins:
            logger.info(
                f"Directional interval switched: {self._directional_interval_mins}m -> {target}m "
                f"(available: {sorted(intervals)})"
            )
            self._directional_interval_mins = target
            self._traded_this_window = False

    # ── Main Loop ───────────────────────────────────────────────

    async def run(self):
        print()
        print("=" * 60)
        print("  BTC-Directional — LIVE (v1.0)")
        print(f"  Bankroll: ${self.config.bankroll:,.2f}")
        a5 = getattr(self.config, 'active_5m', None)
        print(f"  5m Parallel: {'ON (budget=' + str(a5.budget_pct) + '%, max $' + str(a5.max_trade_size_usd) + '/trade, delay=' + str(a5.strategy_delay_secs) + 's)' if a5 and a5.enabled else 'off'}")
        ee = getattr(self.config, 'early_exit', None)
        if ee and ee.enabled:
            mode = "DRY RUN" if ee.dry_run else "LIVE"
            print(f"  Early Exit: {mode} (TP={'$' + str(ee.tp_offset) if ee.tp_enabled else 'off'}, "
                  f"SL={'$' + str(ee.sl_offset) if ee.sl_enabled else 'off'}, "
                  f"Trail={'$' + str(ee.trail_offset) if ee.trail_enabled else 'off'}, "
                  f"poll={ee.poll_interval_secs}s)")
        else:
            print(f"  Early Exit: off")
        rf = getattr(self.config, 'regime', None)
        print(f"  Regime Filter: {'ON (DCR>' + str(rf.dcr_trend_threshold) + ', NR>' + str(rf.nr_trend_threshold) + ')' if rf and rf.enabled else 'off'}")
        dd = self.drawdown_guard
        if dd:
            st = dd.get_status()
            print(f"  Drawdown Guard: ON (tier={st['tier']}, HWM=${st['high_water_mark']:.2f}, dd={st['drawdown_pct']:.1f}%)")
        else:
            print(f"  Drawdown Guard: off")
        print(f"  Position Sizer: {'ON (confidence-scaled)' if self.position_sizer else 'off (flat Kelly)'}")
        print(f"  Entry: {self.config.entry_lead_secs}s before each 15m boundary")
        print(f"  Strategy delay: {getattr(self.config, 'strategy_delay_secs', 0)}s after anchor capture")
        print(f"  Next: {self._format_next_entry()}")
        if self.dashboard:
            print(f"  Dashboard: http://localhost:8765")
        print("=" * 60)
        print()

        # Start dashboard server if enabled
        if self.dashboard:
            await self.dashboard.start()

        # Start persistent RTDS price stream (single websocket for Chainlink + Binance)
        rtds_task = asyncio.create_task(self.oracle.start_rtds_stream())
        logger.info("🔌 RTDS persistent stream launched")

        # Start independent 5m trading loop
        fivem_task = None
        if hasattr(self.config, 'active_5m') and self.config.active_5m.enabled:
            fivem_task = asyncio.create_task(self._5m_loop())
            logger.info("⏱️ [5m] Parallel trading loop launched as independent task")

        # Start early exit monitoring loop
        early_exit_task = None
        if self.early_exit:
            early_exit_task = asyncio.create_task(self._early_exit_loop())
            logger.info("🚪 Early exit loop launched as independent task")

        # Start dashboard live price push
        price_push_task = None
        state_push_task = None
        if self.dashboard:
            price_push_task = asyncio.create_task(self._price_push_loop())
            state_push_task = asyncio.create_task(self._state_push_loop())
            logger.info("📊 Dashboard live price + state push launched")

        self.running = True
        self._start_time = time.time()

        # ── Live bankroll sync on boot ────────────────────────────
        try:
            live_bal = await self.polymarket.get_available_balance_usd()
            if live_bal is not None and live_bal > 0:
                old_cap = self.risk_manager.capital
                self.risk_manager.capital = round(float(live_bal), 2)
                self.risk_manager._daily.start_of_day_capital = self.risk_manager.capital
                self._last_live_bankroll_value = self.risk_manager.capital
                logger.info(
                    f"💰 Boot bankroll sync: ${old_cap:.2f} → ${self.risk_manager.capital:.2f} "
                    f"(live CLOB balance)"
                )
            else:
                logger.warning(f"⚠️ Boot bankroll sync: could not read live balance, using config ${self.risk_manager.capital:.2f}")
        except Exception as e:
            logger.warning(f"⚠️ Boot bankroll sync failed: {e} — using config ${self.risk_manager.capital:.2f}")

        while self.running:
            await self._refresh_directional_interval()

            if self._is_in_entry_window():
                if not self._traded_this_window:
                    boundary = datetime.datetime.fromtimestamp(self._next_boundary())
                    logger.info(f"⏰ ENTRY — targeting {boundary.strftime('%H:%M')}")
                    await self._trading_cycle()
                    self._traded_this_window = True
                    logger.info(f"💤 Next: {self._format_next_entry()}")
            else:
                # ── Resolution polling (runs every tick between cycles) ──
                try:
                    resolved = await self.polymarket.check_resolutions()
                    for r in resolved:
                        is_5m = r.trade_id in self._5m_trade_ids
                        if is_5m:
                            self.risk_manager.record_5m_trade(0, pnl=r.pnl)
                            self._5m_trade_ids.discard(r.trade_id)
                        else:
                            self.risk_manager.record_trade(r.pnl)
                        self.trade_logger.log_resolution({"trade_id": r.trade_id, "outcome": r.outcome, "pnl": r.pnl})
                        # Clean up early exit tracking
                        if self.early_exit:
                            self.early_exit.remove_position(r.trade_id)
                    if resolved:
                        if self.drawdown_guard:
                            self.drawdown_guard.update_bankroll(self.risk_manager.capital)
                        await self._refresh_dashboard()
                except Exception as e:
                    logger.debug(f"Between-cycle resolution check: {e}")

                # Reset _traded_this_window when approaching NEXT entry window
                secs_to_next_entry = self._seconds_until_entry()
                if secs_to_next_entry > 0 and secs_to_next_entry < self.config.entry_lead_secs:
                    self._traded_this_window = False

            await asyncio.sleep(self.config.sleep_poll_secs)

    def stop(self):
        self.running = False
        logger.info("Shutdown initiated")

    async def shutdown(self):
        self.stop()
        await self.oracle.close()
        await self.polymarket.close()
        if self.dashboard:
            await self.dashboard.stop()
        stats = self.polymarket.get_stats()
        if self.early_exit:
            ee_status = self.early_exit.get_status()
            stats["early_exit"] = ee_status
            logger.info(
                f"Early exit stats: {ee_status['exits']} | "
                f"net P&L=${ee_status['total_exit_pnl']:+.2f}"
            )
        self.trade_logger.save_performance({
            "status": "shutdown", "cycles": self._cycle_count,
            "uptime_secs": time.time() - self._start_time, **stats,
        })
        logger.info(f"Stopped after {self._cycle_count} cycles")


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="BTC-Directional — Polymarket Prediction Bot")
    parser.add_argument("--bankroll", type=float, default=500.0, help="Starting bankroll in USD (default: 500)")
    parser.add_argument("--cycles", type=int, default=0, help="Max cycles, 0=unlimited (default: 0)")
    parser.add_argument("--5m", dest="fivem", action="store_true", help="Enable parallel 5m directional trading")
    parser.add_argument("--early-exit", action="store_true", help="Enable early exit system (TP/SL/trailing stop)")
    parser.add_argument("--early-exit-dry-run", action="store_true", help="Early exit dry run: log exits but don't sell")
    parser.add_argument("--dashboard", action="store_true", help="Start WebSocket dashboard on :8765")
    parser.add_argument("--acknowledge-drawdown", action="store_true", help="Acknowledge RED drawdown tier and resume trading")
    parser.add_argument("--no-drawdown-guard", action="store_true", help="Disable drawdown guard (not recommended)")
    parser.add_argument("--no-regime-filter", action="store_true", help="Disable regime filter")
    parser.add_argument("--no-sizer", action="store_true", help="Disable confidence-scaled position sizer (use flat Kelly)")
    parser.add_argument("--sync-live-bankroll", action="store_true", help="Sync risk bankroll from live Polymarket account balance")
    parser.add_argument("--live-bankroll-poll-secs", type=int, default=60, help="Live bankroll sync interval in seconds (default: 60)")
    parser.add_argument("--strategy-delay", type=int, default=None, help="Override strategy_delay_secs (seconds to wait after anchor capture)")
    args = parser.parse_args()

    config = BotConfig(bankroll=args.bankroll)
    config.polymarket.sync_live_bankroll = args.sync_live_bankroll
    config.polymarket.live_bankroll_poll_secs = args.live_bankroll_poll_secs
    config.active_5m.enabled = args.fivem
    config.early_exit.enabled = args.early_exit or args.early_exit_dry_run
    config.early_exit.dry_run = args.early_exit_dry_run
    if args.no_drawdown_guard:
        config.drawdown.enabled = False
    if args.no_regime_filter:
        config.regime.enabled = False
    if args.no_sizer:
        config.sizer.enabled = False
    config._acknowledge_drawdown = args.acknowledge_drawdown

    # Apply strategy delay override if provided via CLI
    if args.strategy_delay is not None:
        config.strategy_delay_secs = max(0, args.strategy_delay)

    bot = BTCPredictionBot(config, dashboard=args.dashboard)

    def handle_signal(sig, frame):
        print("\n\nCtrl+C — shutting down...")
        bot.stop()
    signal.signal(signal.SIGINT, handle_signal)

    try:
        if args.cycles > 0:
            bot._start_time = time.time()
            bot.running = True
            completed = 0
            print(f"\nRunning {args.cycles} cycles | Bankroll: ${args.bankroll}")
            print(f"Next: {bot._format_next_entry()}\n")
            while completed < args.cycles and bot.running:
                await bot._refresh_directional_interval()

                if bot._is_in_entry_window():
                    if not bot._traded_this_window:
                        await bot._trading_cycle()
                        bot._traded_this_window = True
                        completed += 1
                        if completed < args.cycles:
                            logger.info(f"Cycle {completed}/{args.cycles}. Next: {bot._format_next_entry()}")
                else:
                    bot._traded_this_window = False
                await asyncio.sleep(bot.config.sleep_poll_secs)
        else:
            await bot.run()
    finally:
        await bot.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
