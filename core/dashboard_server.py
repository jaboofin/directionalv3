"""
Dashboard Server — HTTP + WebSocket via aiohttp.

  http://localhost:8765      → Dashboard HTML page
  ws://localhost:8765/ws     → Live state broadcast
  http://localhost:8765/state → JSON snapshot

  python bot.py --bankroll 500 --dashboard
  → Open http://localhost:8765 in your browser
"""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Optional

import aiohttp
from aiohttp import web

logger = logging.getLogger("dashboard")

_DASHBOARD_HTML = Path(__file__).resolve().parent.parent / "dashboard.html"


class DashboardServer:
    def __init__(self, host="0.0.0.0", port=8765):
        self.host = host
        self.port = port
        self.clients: set[web.WebSocketResponse] = set()
        self._state: dict = {}
        self._running = False
        self._runner: Optional[web.AppRunner] = None

    async def start(self):
        app = web.Application()
        app.router.add_get("/", self._handle_page)
        app.router.add_get("/ws", self._handle_ws)
        app.router.add_get("/state", self._handle_state)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        self._running = True
        logger.info(f"Dashboard: http://localhost:{self.port}")

    async def _handle_page(self, request):
        try:
            html = _DASHBOARD_HTML.read_text(encoding="utf-8")
            return web.Response(text=html, content_type="text/html")
        except FileNotFoundError:
            return web.Response(
                text="<h1>dashboard.html not found</h1><p>Expected at: {}</p>".format(_DASHBOARD_HTML),
                content_type="text/html", status=404,
            )

    async def _handle_state(self, request):
        return web.json_response(self._state)

    async def _handle_ws(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.clients.add(ws)
        logger.info(f"Dashboard client connected ({len(self.clients)} total)")
        try:
            if self._state:
                await ws.send_json(self._state)
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.PING:
                    await ws.pong(msg.data)
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            self.clients.discard(ws)
            logger.info(f"Dashboard client disconnected ({len(self.clients)} remaining)")
        return ws

    async def broadcast(self, state: dict):
        self._state = state
        dead = set()
        for ws in self.clients:
            try:
                await ws.send_json(state)
            except Exception:
                dead.add(ws)
        self.clients -= dead

    async def stop(self):
        self._running = False
        for ws in list(self.clients):
            await ws.close()
        self.clients.clear()
        if self._runner:
            await self._runner.cleanup()
        logger.info("Dashboard server stopped")

    @property
    def client_count(self):
        return len(self.clients)

    @property
    def is_running(self):
        return self._running


def build_dashboard_state(cycle, consensus, anchor, decision, risk_manager,
                          polymarket_client, config, early_exit_manager=None,
                          regime_filter=None, last_regime=None, drawdown_guard=None,
                          position_sizer=None):
    """Build the JSON state dict that gets broadcast to dashboard clients."""
    stats = polymarket_client.get_stats()
    risk_status = risk_manager.get_status()
    open_trades = polymarket_client.get_trade_records()
    live_capital = round(risk_manager.capital, 2)

    # Signals
    signals = {}
    for s in (decision.signals if decision else []):
        signals[s.name] = {
            "direction": s.direction.value,
            "strength": round(s.strength, 3),
            "raw_value": round(s.raw_value, 4),
            "description": s.description,
        }

    # Positions
    open_pos = []
    for t in open_trades:
        if t.outcome is None:
            open_pos.append({
                "id": t.trade_id, "direction": t.direction,
                "size_usd": t.size_usd, "entry_price": t.entry_price,
                "confidence": t.confidence, "timestamp": t.timestamp,
                "oracle_price": t.oracle_price_at_entry,
            })

    closed_pos = []
    for t in open_trades:
        if t.outcome is not None:
            closed_pos.append({
                "id": t.trade_id, "direction": t.direction,
                "size_usd": t.size_usd, "entry_price": t.entry_price,
                "confidence": t.confidence, "pnl": t.pnl,
                "outcome": t.outcome, "timestamp": t.timestamp,
            })

    # Early exit positions
    ee_positions = {}
    ee_stats = None
    if early_exit_manager:
        ee_stats = early_exit_manager.get_status()
        for tid, pos in early_exit_manager.get_tracked().items():
            ee_positions[tid] = {
                "entry_price": pos.entry_price,
                "conviction": pos.conviction,
                "size_usd": pos.size_usd,
                "tp_price": pos.tp_price,
                "sl_price": pos.sl_price,
                "trail_active": pos.trail_active,
                "trail_peak": pos.trail_peak if pos.trail_active else None,
                "trail_trigger": pos.trail_trigger_price if pos.trail_active else None,
                "trail_activation_price": pos.trail_activation_price,
                "time_remaining_secs": round(pos.time_remaining_secs, 0),
                "hold_secs": round(pos.hold_duration_secs, 0),
                "token_id": pos.token_id[:20] + "..." if pos.token_id else "",
                "live_bid": round(getattr(pos, '_live_bid', 0), 4),
            }

    return {
        "type": "state",
        "timestamp": time.time(),
        "cycle": cycle,
        "oracle": {
            "price": consensus.price if consensus else 0,
            "chainlink": consensus.chainlink_price if consensus else None,
            "sources": consensus.sources if consensus else [],
            "spread_pct": consensus.spread_pct if consensus else 0,
        },
        "anchor": {
            "open_price": anchor.open_price if anchor else None,
            "source": anchor.source if anchor else None,
            "drift_pct": decision.drift_pct if decision else None,
        },
        "strategy": {
            "direction": decision.direction.value if decision else "hold",
            "confidence": decision.confidence if decision else 0,
            "should_trade": decision.should_trade if decision else False,
            "reason": decision.reason if decision else "",
            "drift_pct": decision.drift_pct if decision else None,
            "volatility_pct": decision.volatility_pct if decision else 0,
        },
        "signals": signals,
        "stats": {
            "wins": stats.get("wins", 0),
            "losses": stats.get("losses", 0),
            "win_rate": stats.get("win_rate", 0),
            "total_pnl": stats.get("total_pnl", 0),
            "total_wagered": stats.get("total_wagered", 0),
            "total_trades": stats.get("total_trades", 0),
            "completed": stats.get("completed", 0),
            "pending": stats.get("pending", 0),
        },
        "risk": {
            "capital": live_capital,
            "daily_trades": risk_status.get("daily_trades", 0),
            "max_daily_trades": config.risk.max_daily_trades,
            "daily_pnl": risk_status.get("daily_pnl", 0),
            "daily_loss_pct": risk_status.get("daily_loss_pct", 0),
            "consecutive_losses": risk_status.get("consecutive_losses", 0),
            "cooldown_active": risk_status.get("in_cooldown", False),
            "total_pnl": risk_status.get("total_pnl", 0),
            "5m_trades": risk_status.get("5m_trades", 0),
            "5m_pnl": risk_status.get("5m_pnl", 0),
        },
        "positions": {"open": open_pos, "closed": closed_pos[-50:]},
        "early_exit": {
            "enabled": early_exit_manager is not None,
            "positions": ee_positions,
            "stats": ee_stats,
        },
        "regime": {
            "enabled": regime_filter is not None,
            "state": last_regime.value if last_regime else "UNKNOWN",
            "snapshot": regime_filter.get_snapshot().to_dict() if regime_filter and regime_filter.get_snapshot() else None,
            "stats": regime_filter.get_stats() if regime_filter else None,
        },
        "drawdown": {
            "enabled": drawdown_guard is not None,
            "tier": drawdown_guard.get_status()["tier"] if drawdown_guard else "GREEN",
            "drawdown_pct": drawdown_guard.get_status()["drawdown_pct"] if drawdown_guard else 0,
            "hwm": drawdown_guard.get_status()["high_water_mark"] if drawdown_guard else 0,
            "size_mult": drawdown_guard.get_size_multiplier() if drawdown_guard else 1.0,
            "halted": drawdown_guard.is_halted() if drawdown_guard else False,
        },
        "config": {
            "bankroll": live_capital,
            "fivem_enabled": getattr(getattr(config, 'active_5m', None), 'enabled', False),
            "early_exit_enabled": early_exit_manager is not None,
            "early_exit_dry_run": getattr(getattr(config, 'early_exit', None), 'dry_run', False),
            "regime_filter_enabled": regime_filter is not None,
            "drawdown_guard_enabled": drawdown_guard is not None,
            "position_sizer_enabled": position_sizer is not None,
        },
    }
