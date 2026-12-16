#!/usr/bin/env python3
"""
ATAL 2.0V Smart 2 — Unified Single-File Autonomous Trading Bot (main.py)
Combines Configuration, Universal Exchange Adapter, Strategy Engine, and Bot Runner
into a single self-contained file ready for GitHub / direct execution.
"""

import logging
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import ccxt
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ATAL.Main")


# ==============================================================================
# 1. CONFIGURATION, MODES &amp; RISK PARAMETERS (from config.py)
# ==============================================================================

@dataclass
class ModeParams:
    name: str
    timeframes: List[str]
    primary_timeframe: str
    atr_initial_multiplier: float
    atr_tight_multiplier: float
    take_profit_rr: float
    rsi_overbought: float
    rsi_oversold: float
    volume_spike_ratio: float
    require_next_candle_confirm: bool


@dataclass
class BotConfig:
    bot_name: str = "ATAL 2.0V Smart 2"
    exchange_id: str = os.getenv("EXCHANGE_ID", "binance")
    api_key: str = os.getenv("EXCHANGE_API_KEY", "")
    api_secret: str = os.getenv("EXCHANGE_API_SECRET", "")
    paper_trading: bool = os.getenv("PAPER_TRADING", "true").lower() == "true"
    initial_demo_capital: float = float(os.getenv("INITIAL_DEMO_CAPITAL", "10000.0"))
    symbols: List[str] = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT"])
    strategy_mode: str = os.getenv("STRATEGY_MODE", "HYBRID")  # HYBRID | NORMAL | SCALPING

    # Core Indicator Settings (Strictly RSI, 200 EMA, ATR, Volume)
    ema_trend_period: int = 200
    rsi_period: int = 14
    atr_period: int = 14
    volume_ma_period: int = 20
    min_signal_confidence: float = 0.65

    # Risk Management &amp; Circuit Breakers
    risk_per_trade_pct: float = 0.0125        # 1.25% (within 1% - 1.5% limit)
    daily_loss_limit_pct: float = 0.03        # 3% Daily Loss Limit
    drawdown_warning_pct: float = 0.05        # 5% Drawdown Warning
    hard_circuit_breaker_pct: float = 0.10    # 10% Hard Circuit Breaker
    max_open_positions: int = 2               # Max 1 active per asset / coordinated exposure
    consecutive_loss_limit: int = 3           # Reduce size by 50% after 3 consecutive losses
    normal_breakout_timeout_hrs: int = 48     # 48h timeout -&gt; Moderation Mode
    stale_data_max_seconds: float = 5.0       # Emergency stop if market data &gt; 5s stale

    # Simulation &amp; Persistence
    simulated_fee_pct: float = 0.001          # 0.1% exchange fee simulation
    simulated_slippage_pct: float = 0.0005    # 0.05% slippage simulation
    db_path: str = os.getenv("DB_PATH", "atal_state.db")
    loop_interval_seconds: int = 5

    modes: Dict[str, ModeParams] = field(default_factory=lambda: {
        "NORMAL": ModeParams(
            name="NORMAL",
            timeframes=["15m", "1h", "4h"],
            primary_timeframe="1h",
            atr_initial_multiplier=2.5,
            atr_tight_multiplier=1.5,
            take_profit_rr=1.5,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            volume_spike_ratio=1.5,
            require_next_candle_confirm=True,
        ),
        "SCALPING": ModeParams(
            name="SCALPING",
            timeframes=["1m", "5m"],
            primary_timeframe="5m",
            atr_initial_multiplier=1.5,
            atr_tight_multiplier=1.0,
            take_profit_rr=1.5,
            rsi_overbought=68.0,
            rsi_oversold=32.0,
            volume_spike_ratio=1.3,
            require_next_candle_confirm=False,
        ),
    })


# ==============================================================================
# 2. UNIVERSAL EXCHANGE ADAPTER, PAPER ENGINE &amp; SAFETY GUARDS (from exchange.py)
# ==============================================================================

class UniversalExchangeAdapter:
    """Modular exchange connector with paper trading simulation, duplicate order guard, and stale-data check."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.paper_trading = config.paper_trading
        self.paper_balance_usdt = config.initial_demo_capital
        self.processed_client_order_ids = set()
        self.last_data_timestamp: Dict[str, float] = {}
        self.ex_logger = logging.getLogger("ATAL.Exchange")

        exchange_cls = getattr(ccxt, config.exchange_id)
        self.client = exchange_cls({
            "apiKey": config.api_key if not self.paper_trading else "",
            "secret": config.api_secret if not self.paper_trading else "",
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        })
        self.client.load_markets()
        if not self.paper_trading:
            self._verify_api_permissions()

    def _verify_api_permissions(self) -&gt; None:
        if not self.config.api_key or not self.config.api_secret:
            raise RuntimeError("Live trading enabled without API credentials.")
        self.ex_logger.info("Live exchange API initialized. Ensure withdrawal permissions are disabled on exchange.")

    def reset_demo_balance(self, amount: Optional[float] = None) -&gt; float:
        self.paper_balance_usdt = amount if amount is not None else self.config.initial_demo_capital
        self.ex_logger.info(f"Demo balance reset to ${self.paper_balance_usdt:.2f} USDT")
        return self.paper_balance_usdt

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 250) -&gt; pd.DataFrame:
        raw = self.client.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if not raw:
            raise RuntimeError(f"Empty OHLCV data received for {symbol} ({timeframe})")
        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        self.last_data_timestamp[symbol] = time.time()
        return df

    def fetch_live_price(self, symbol: str) -&gt; float:
        ticker = self.client.fetch_ticker(symbol)
        price = float(ticker["last"])
        self.last_data_timestamp[symbol] = time.time()
        return price

    def is_data_stale(self, symbol: str) -&gt; bool:
        last_ts = self.last_data_timestamp.get(symbol, 0.0)
        return (time.time() - last_ts) &gt; self.config.stale_data_max_seconds

    def get_available_usdt(self) -&gt; float:
        if self.paper_trading:
            return self.paper_balance_usdt
        balance = self.client.fetch_balance()
        return float(balance.get("USDT", {}).get("free", 0.0))

    def execute_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        reference_price: float,
        client_order_id: Optional[str] = None,
    ) -&gt; Dict:
        oid = client_order_id or f"ATAL-{uuid.uuid4().hex[:12]}"
        if oid in self.processed_client_order_ids:
            self.ex_logger.warning(f"Duplicate order blocked: {oid}")
            return {"status": "duplicate_blocked", "order_id": oid}

        market = self.client.market(symbol)
        precision_qty = float(self.client.amount_to_precision(symbol, quantity))
        min_notional = float(market.get("limits", {}).get("cost", {}).get("min") or 10.0)

        if precision_qty &lt;= 0 or (precision_qty * reference_price) &lt; min_notional:
            raise ValueError(f"Order size {precision_qty} {symbol} below exchange min notional ({min_notional} USDT)")

        self.processed_client_order_ids.add(oid)

        if self.paper_trading:
            slippage = self.config.simulated_slippage_pct
            fill_price = reference_price * (1 + slippage if side.upper() == "BUY" else 1 - slippage)
            notional = precision_qty * fill_price
            fee = notional * self.config.simulated_fee_pct

            if side.upper() == "BUY":
                total_cost = notional + fee
                if total_cost &gt; self.paper_balance_usdt:
                    raise RuntimeError(f"Insufficient demo balance: need {total_cost:.2f}, have {self.paper_balance_usdt:.2f}")
                self.paper_balance_usdt -= total_cost
            else:
                self.paper_balance_usdt += (notional - fee)

            return {
                "status": "filled",
                "mode": "PAPER",
                "order_id": oid,
                "symbol": symbol,
                "side": side.upper(),
                "quantity": precision_qty,
                "fill_price": fill_price,
                "fee_usdt": fee,
                "timestamp": time.time(),
            }

        order = self.client.create_market_order(
            symbol=symbol,
            side=side.lower(),
            amount=precision_qty,
            params={"newClientOrderId": oid},
        )
        return {
            "status": order.get("status", "filled"),
            "mode": "LIVE",
            "order_id": order.get("id", oid),
            "symbol": symbol,
            "side": side.upper(),
            "quantity": float(order.get("filled", precision_qty)),
            "fill_price": float(order.get("average") or reference_price),
            "fee_usdt": float((order.get("fee") or {}).get("cost", 0.0)),
            "timestamp": time.time(),
        }


# ==============================================================================
# 3. STRATEGY ENGINE: INDICATORS, REGIME DETECTION &amp; TRAILING STOP (from strategy.py)
# ==============================================================================

@dataclass
class TradeSignal:
    action: str               # BUY | SELL | NO_TRADE
    symbol: str
    engine_mode: str          # NORMAL | SCALPING
    confidence: float
    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    regime: str
    reason: str


class ATALStrategyEngine:
    """Core indicator engine (RSI, RSI Divergence, 200 EMA, Volume, ATR), regime detector, and protected trailing stop."""

    def __init__(self, config: BotConfig):
        self.config = config

    def compute_indicators(self, df: pd.DataFrame) -&gt; pd.DataFrame:
        data = df.copy()
        data["ema200"] = data["close"].ewm(span=self.config.ema_trend_period, adjust=False).mean()

        delta = data["close"].diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / self.config.rsi_period, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / self.config.rsi_period, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        data["rsi"] = 100 - (100 / (1 + rs))

        high_low = data["high"] - data["low"]
        high_close = (data["high"] - data["close"].shift()).abs()
        low_close = (data["low"] - data["close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        data["atr"] = tr.ewm(alpha=1 / self.config.atr_period, adjust=False).mean()

        data["vol_ma"] = data["volume"].rolling(self.config.volume_ma_period).mean()
        data["vol_ratio"] = data["volume"] / data["vol_ma"].replace(0, np.nan)
        return data

    def detect_rsi_divergence(self, df: pd.DataFrame, lookback: int = 14) -&gt; str:
        if len(df) &lt; lookback + 5:
            return "NONE"
        recent = df.iloc[-lookback:]
        price_low_now = recent["low"].iloc[-1]
        price_low_prev = recent["low"].iloc[:-3].min()
        rsi_low_now = recent["rsi"].iloc[-1]
        rsi_low_prev = recent["rsi"].iloc[:-3].min()

        if price_low_now &lt; price_low_prev and rsi_low_now &gt; rsi_low_prev and rsi_low_now &lt; 45:
            return "BULLISH"

        price_high_now = recent["high"].iloc[-1]
        price_high_prev = recent["high"].iloc[:-3].max()
        rsi_high_now = recent["rsi"].iloc[-1]
        rsi_high_prev = recent["rsi"].iloc[:-3].max()

        if price_high_now &gt; price_high_prev and rsi_high_now &lt; rsi_high_prev and rsi_high_now &gt; 55:
            return "BEARISH"

        return "NONE"

    def detect_market_regime(self, df: pd.DataFrame) -&gt; Tuple[str, str]:
        last = df.iloc[-1]
        atr_pct = last["atr"] / last["close"]
        ema_slope = (df["ema200"].iloc[-1] - df["ema200"].iloc[-10]) / df["ema200"].iloc[-10]

        if atr_pct &lt; 0.0015:
            return "LOW_VOLATILITY", "NO_TRADE"
        if abs(ema_slope) &gt; 0.003 and atr_pct &gt;= 0.004:
            return "TRENDING", "NORMAL"
        if atr_pct &gt;= 0.0025:
            return "HIGH_VOLATILITY", "SCALPING"
        return "SIDEWAYS", "SCALPING"

    def select_active_engine(self, df_1h: pd.DataFrame) -&gt; Tuple[str, str]:
        regime, recommended = self.detect_market_regime(df_1h)
        if self.config.strategy_mode == "NORMAL":
            return regime, "NORMAL"
        if self.config.strategy_mode == "SCALPING":
            return regime, "SCALPING"
        return regime, recommended

    def evaluate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        engine_mode: str,
        regime: str,
        moderation_mode: bool = False,
    ) -&gt; TradeSignal:
        if regime == "LOW_VOLATILITY" or engine_mode == "NO_TRADE":
            return TradeSignal(
                "NO_TRADE", symbol, engine_mode, 0.0,
                float(df["close"].iloc[-1]), 0.0, 0.0, 0.0,
                regime, "Low volatility / uncertain market",
            )

        params: ModeParams = self.config.modes[engine_mode]
        last = df.iloc[-1]
        prev = df.iloc[-2]
        price = float(last["close"])
        ema200 = float(last["ema200"])
        rsi = float(last["rsi"])
        atr = float(last["atr"])
        vol_ratio = float(last["vol_ratio"] if not pd.isna(last["vol_ratio"]) else 0.0)
        divergence = self.detect_rsi_divergence(df)

        confidence = 0.0
        action = "NO_TRADE"
        reasons = []

        if engine_mode == "NORMAL":
            resistance = df["high"].iloc[-22:-2].max()
            support = df["low"].iloc[-22:-2].min()

            # Breakout + next-candle confirmation + 200 EMA + Volume Spike
            bull_breakout = prev["close"] &gt; resistance and last["close"] &gt; prev["close"] and price &gt; ema200
            bear_breakout = prev["close"] &lt; support and last["close"] &lt; prev["close"] and price &lt; ema200

            if moderation_mode and divergence == "BULLISH" and price &gt; ema200:
                action = "BUY"
                confidence += 0.45
                reasons.append("48h Moderation Bullish RSI Divergence")
            elif bull_breakout and rsi &lt; params.rsi_overbought:
                action = "BUY"
                confidence += 0.45
                reasons.append("Confirmed Bullish Breakout &gt; 200 EMA")
            elif moderation_mode and divergence == "BEARISH" and price &lt; ema200:
                action = "SELL"
                confidence += 0.45
                reasons.append("48h Moderation Bearish RSI Divergence")
            elif bear_breakout and rsi &gt; params.rsi_oversold:
                action = "SELL"
                confidence += 0.45
                reasons.append("Confirmed Bearish Breakdown &lt; 200 EMA")

            if action != "NO_TRADE":
                if vol_ratio &gt;= params.volume_spike_ratio:
                    confidence += 0.25
                    reasons.append(f"Volume spike ({vol_ratio:.2f}x)")
                if (action == "BUY" and divergence == "BULLISH") or (action == "SELL" and divergence == "BEARISH"):
                    confidence += 0.20
                    reasons.append(f"{divergence} RSI Divergence")
                if 40 &lt;= rsi &lt;= 65:
                    confidence += 0.10

        elif engine_mode == "SCALPING":
            # Fast pullback &amp; price reclaim around 200 EMA with momentum &amp; volume confirmation
            bull_reclaim = (
                price &gt; ema200
                and prev["low"] &lt;= ema200 * 1.002
                and last["close"] &gt; last["open"]
                and rsi &lt; params.rsi_overbought
            )
            bear_reclaim = (
                price &lt; ema200
                and prev["high"] &gt;= ema200 * 0.998
                and last["close"] &lt; last["open"]
                and rsi &gt; params.rsi_oversold
            )

            if bull_reclaim:
                action = "BUY"
                confidence += 0.45
                reasons.append("Scalp 200 EMA Bullish Reclaim")
            elif bear_reclaim:
                action = "SELL"
                confidence += 0.45
                reasons.append("Scalp 200 EMA Bearish Rejection")

            if action != "NO_TRADE":
                if vol_ratio &gt;= params.volume_spike_ratio:
                    confidence += 0.25
                    reasons.append(f"Volume confirmation ({vol_ratio:.2f}x)")
                if (action == "BUY" and divergence == "BULLISH") or (action == "SELL" and divergence == "BEARISH"):
                    confidence += 0.20
                    reasons.append(f"{divergence} RSI Divergence")
                if 42 &lt;= rsi &lt;= 62:
                    confidence += 0.10

        if action == "NO_TRADE" or confidence &lt; self.config.min_signal_confidence:
            return TradeSignal(
                "NO_TRADE", symbol, engine_mode, round(confidence, 2),
                price, 0.0, 0.0, atr, regime,
                "; ".join(reasons) if reasons else "No high-confidence setup",
            )

        stop_dist = atr * params.atr_initial_multiplier
        if action == "BUY":
            stop_loss = price - stop_dist
            take_profit = price + (stop_dist * params.take_profit_rr)
        else:
            stop_loss = price + stop_dist
            take_profit = price - (stop_dist * params.take_profit_rr)

        return TradeSignal(
            action=action,
            symbol=symbol,
            engine_mode=engine_mode,
            confidence=round(min(confidence, 1.0), 2),
            entry_price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=atr,
            regime=regime,
            reason="; ".join(reasons),
        )

    def update_trailing_stop(
        self,
        side: str,
        entry_price: float,
        current_price: float,
        current_stop: float,
        atr: float,
        ema200: float,
        engine_mode: str,
    ) -&gt; float:
        """Two-stage protected ATR trailing stop: tightens in profit or counter-200 EMA, never moves backward."""
        params: ModeParams = self.config.modes[engine_mode]
        in_profit = (current_price &gt; entry_price) if side == "BUY" else (current_price &lt; entry_price)
        against_ema = (current_price &lt; ema200) if side == "BUY" else (current_price &gt; ema200)

        multiplier = params.atr_tight_multiplier if (in_profit or against_ema) else params.atr_initial_multiplier
        if side == "BUY":
            candidate_stop = current_price - (atr * multiplier)
            return max(current_stop, candidate_stop)
        else:
            candidate_stop = current_price + (atr * multiplier)
            return min(current_stop, candidate_stop)


# ==============================================================================
# 4. PERSISTENCE, CIRCUIT BREAKERS &amp; AUTONOMOUS EXECUTION LOOP (from main.py)
# ==============================================================================

class StateStore:
    """SQLite persistence for crash recovery, open positions, and post-trade self-learning records."""

    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self) -&gt; None:
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS open_positions (
                symbol TEXT PRIMARY KEY,
                side TEXT NOT NULL,
                engine_mode TEXT NOT NULL,
                quantity REAL NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                opened_at REAL NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS trade_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                engine_mode TEXT NOT NULL,
                quantity REAL NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                pnl_usdt REAL NOT NULL,
                exit_reason TEXT NOT NULL,
                closed_at REAL NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS bot_metrics (
                key TEXT PRIMARY KEY,
                value REAL NOT NULL
            )
        """)
        self.conn.commit()

    def get_open_positions(self) -&gt; Dict[str, Dict]:
        rows = self.conn.execute("SELECT * FROM open_positions").fetchall()
        return {row["symbol"]: dict(row) for row in rows}

    def save_position(self, pos: Dict) -&gt; None:
        self.conn.execute("""
            INSERT OR REPLACE INTO open_positions
            (symbol, side, engine_mode, quantity, entry_price, stop_loss, take_profit, opened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pos["symbol"], pos["side"], pos["engine_mode"], pos["quantity"],
            pos["entry_price"], pos["stop_loss"], pos["take_profit"], pos["opened_at"]
        ))
        self.conn.commit()

    def update_position_stop(self, symbol: str, new_stop: float) -&gt; None:
        self.conn.execute("UPDATE open_positions SET stop_loss = ? WHERE symbol = ?", (new_stop, symbol))
        self.conn.commit()

    def delete_position(self, symbol: str) -&gt; None:
        self.conn.execute("DELETE FROM open_positions WHERE symbol = ?", (symbol,))
        self.conn.commit()

    def record_closed_trade(
        self, symbol: str, side: str, engine_mode: str,
        quantity: float, entry_price: float, exit_price: float,
        pnl_usdt: float, exit_reason: str
    ) -&gt; None:
        self.conn.execute("""
            INSERT INTO trade_history
            (symbol, side, engine_mode, quantity, entry_price, exit_price, pnl_usdt, exit_reason, closed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (symbol, side, engine_mode, quantity, entry_price, exit_price, pnl_usdt, exit_reason, time.time()))
        self.conn.commit()

    def get_metric(self, key: str, default: float) -&gt; float:
        row = self.conn.execute("SELECT value FROM bot_metrics WHERE key = ?", (key,)).fetchone()
        return float(row["value"]) if row else default

    def set_metric(self, key: str, value: float) -&gt; None:
        self.conn.execute("INSERT OR REPLACE INTO bot_metrics (key, value) VALUES (?, ?)", (key, value))
        self.conn.commit()


class ATALBotRunner:
    """Autonomous execution controller with risk circuit breakers, crash recovery, and hybrid coordination."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.exchange = UniversalExchangeAdapter(config)
        self.strategy = ATALStrategyEngine(config)
        self.store = StateStore(config.db_path)

        self.auto_trade_enabled = True
        self.emergency_stopped = False
        self.peak_equity = self.store.get_metric("peak_equity", config.initial_demo_capital)
        self.daily_start_equity = self.store.get_metric("daily_start_equity", config.initial_demo_capital)
        self.consecutive_scalp_losses = int(self.store.get_metric("consecutive_scalp_losses", 0))
        self.last_normal_trade_ts = self.store.get_metric("last_normal_trade_ts", time.time())

    def compute_total_equity(self, prices: Dict[str, float]) -&gt; float:
        free_usdt = self.exchange.get_available_usdt()
        open_positions = self.store.get_open_positions()
        position_value = 0.0
        for sym, pos in open_positions.items():
            mark = prices.get(sym, pos["entry_price"])
            if pos["side"] == "BUY":
                position_value += pos["quantity"] * mark
            else:
                pnl = (pos["entry_price"] - mark) * pos["quantity"]
                position_value += (pos["entry_price"] * pos["quantity"]) + pnl
        return free_usdt + position_value

    def close_all_positions(self, prices: Dict[str, float], reason: str) -&gt; None:
        open_positions = self.store.get_open_positions()
        for sym, pos in open_positions.items():
            mark = prices.get(sym) or self.exchange.fetch_live_price(sym)
            exit_side = "SELL" if pos["side"] == "BUY" else "BUY"
            res = self.exchange.execute_order(sym, exit_side, pos["quantity"], mark)
            fill_price = float(res.get("fill_price", mark))
            pnl = ((fill_price - pos["entry_price"]) if pos["side"] == "BUY" else (pos["entry_price"] - fill_price)) * pos["quantity"]
            self.store.record_closed_trade(
                sym, pos["side"], pos["engine_mode"], pos["quantity"],
                pos["entry_price"], fill_price, pnl, reason
            )
            self.store.delete_position(sym)
            if pos["engine_mode"] == "SCALPING":
                if pnl &lt; 0:
                    self.consecutive_scalp_losses += 1
                else:
                    self.consecutive_scalp_losses = 0
                self.store.set_metric("consecutive_scalp_losses", self.consecutive_scalp_losses)
            logger.info(f"[CLOSED] {sym} ({pos['engine_mode']}) | Reason: {reason} | PnL: ${pnl:.2f} USDT")

    def check_circuit_breakers(self, equity: float, prices: Dict[str, float]) -&gt; bool:
        if equity &gt; self.peak_equity:
            self.peak_equity = equity
            self.store.set_metric("peak_equity", self.peak_equity)

        drawdown = (self.peak_equity - equity) / self.peak_equity if self.peak_equity &gt; 0 else 0.0
        daily_loss = (self.daily_start_equity - equity) / self.daily_start_equity if self.daily_start_equity &gt; 0 else 0.0

        if drawdown &gt;= self.config.hard_circuit_breaker_pct:
            logger.critical(f"HARD CIRCUIT BREAKER ({drawdown:.2%} drawdown). Closing all positions and halting!")
            self.close_all_positions(prices, "HARD_CIRCUIT_BREAKER_10PCT")
            self.emergency_stopped = True
            self.auto_trade_enabled = False
            return False

        if drawdown &gt;= self.config.drawdown_warning_pct:
            logger.warning(f"DRAWDOWN WARNING: Portfolio drawdown at {drawdown:.2%}")

        if daily_loss &gt;= self.config.daily_loss_limit_pct:
            logger.warning(f"DAILY LOSS LIMIT ({daily_loss:.2%}) reached. Pausing new entries.")
            self.auto_trade_enabled = False
            return False

        return self.auto_trade_enabled and not self.emergency_stopped

    def calculate_position_size(self, equity: float, entry_price: float, stop_loss: float, engine_mode: str) -&gt; float:
        stop_distance = abs(entry_price - stop_loss)
        if stop_distance &lt;= 0:
            return 0.0
        risk_amount = equity * self.config.risk_per_trade_pct
        if engine_mode == "SCALPING" and self.consecutive_scalp_losses &gt;= self.config.consecutive_loss_limit:
            risk_amount *= 0.5  # 50% size reduction after 3 consecutive scalping losses
        return risk_amount / stop_distance

    def step(self) -&gt; None:
        prices: Dict[str, float] = {}
        indicators_1h: Dict[str, pd.DataFrame] = {}

        for sym in self.config.symbols:
            df_1h = self.exchange.fetch_ohlcv(sym, "1h", limit=250)
            if self.exchange.is_data_stale(sym):
                logger.critical(f"STALE DATA DETECTED for {sym} (&gt; {self.config.stale_data_max_seconds}s). Halting!")
                self.emergency_stopped = True
                return
            indicators_1h[sym] = self.strategy.compute_indicators(df_1h)
            prices[sym] = float(indicators_1h[sym]["close"].iloc[-1])

        equity = self.compute_total_equity(prices)
        can_open_new = self.check_circuit_breakers(equity, prices)
        open_positions = self.store.get_open_positions()

        # 1. Manage existing open positions (protected trailing stop + TP/SL exit)
        for sym, pos in list(open_positions.items()):
            df_ind = indicators_1h[sym]
            current_price = prices[sym]
            atr = float(df_ind["atr"].iloc[-1])
            ema200 = float(df_ind["ema200"].iloc[-1])

            new_stop = self.strategy.update_trailing_stop(
                pos["side"], pos["entry_price"], current_price,
                pos["stop_loss"], atr, ema200, pos["engine_mode"]
            )
            if new_stop != pos["stop_loss"]:
                self.store.update_position_stop(sym, new_stop)
                pos["stop_loss"] = new_stop

            hit_sl = (current_price &lt;= pos["stop_loss"]) if pos["side"] == "BUY" else (current_price &gt;= pos["stop_loss"])
            hit_tp = (current_price &gt;= pos["take_profit"]) if pos["side"] == "BUY" else (current_price &lt;= pos["take_profit"])

            if hit_sl or hit_tp:
                reason = "TAKE_PROFIT" if hit_tp else "TRAILING_STOP_LOSS"
                exit_side = "SELL" if pos["side"] == "BUY" else "BUY"
                res = self.exchange.execute_order(sym, exit_side, pos["quantity"], current_price)
                fill_price = float(res.get("fill_price", current_price))
                pnl = ((fill_price - pos["entry_price"]) if pos["side"] == "BUY" else (pos["entry_price"] - fill_price)) * pos["quantity"]
                self.store.record_closed_trade(
                    sym, pos["side"], pos["engine_mode"], pos["quantity"],
                    pos["entry_price"], fill_price, pnl, reason
                )
                self.store.delete_position(sym)
                if pos["engine_mode"] == "SCALPING":
                    self.consecutive_scalp_losses = (self.consecutive_scalp_losses + 1) if pnl &lt; 0 else 0
                    self.store.set_metric("consecutive_scalp_losses", self.consecutive_scalp_losses)
                logger.info(f"[EXIT] {sym} | {reason} @ {fill_price:.2f} | PnL: ${pnl:.2f} USDT")

        if not can_open_new:
            return

        # 2. Evaluate new hybrid entries
        open_positions = self.store.get_open_positions()
        if len(open_positions) &gt;= self.config.max_open_positions:
            return

        moderation_mode = (time.time() - self.last_normal_trade_ts) &gt;= (self.config.normal_breakout_timeout_hrs * 3600)

        for sym in self.config.symbols:
            if sym in open_positions:
                continue  # Prevent duplicate same-asset exposure

            regime, active_engine = self.strategy.select_active_engine(indicators_1h[sym])
            if active_engine == "NO_TRADE":
                logger.info(f"[HEARTBEAT] {sym} | Regime: {regime} -&gt; NO TRADE")
                continue

            tf = self.config.modes[active_engine].primary_timeframe
            df_tf = indicators_1h[sym] if tf == "1h" else self.strategy.compute_indicators(
                self.exchange.fetch_ohlcv(sym, tf, limit=250)
            )
            signal = self.strategy.evaluate_signal(sym, df_tf, active_engine, regime, moderation_mode=moderation_mode)

            if signal.action == "NO_TRADE":
                logger.info(f"[HEARTBEAT] {sym} ({active_engine}/{regime}) | NO TRADE: {signal.reason}")
                continue

            # Coordinate directional risk across BTC/USDT &amp; ETH/USDT
            if any(p["side"] == signal.action for p in open_positions.values()):
                logger.info(f"[RISK GUARD] Skipping {sym} {signal.action}: correlated directional position already active.")
                continue

            qty = self.calculate_position_size(equity, signal.entry_price, signal.stop_loss, active_engine)
            if qty &lt;= 0:
                continue

            try:
                order = self.exchange.execute_order(sym, signal.action, qty, signal.entry_price)
                if order.get("status") == "filled":
                    fill_price = float(order["fill_price"])
                    self.store.save_position({
                        "symbol": sym,
                        "side": signal.action,
                        "engine_mode": active_engine,
                        "quantity": float(order["quantity"]),
                        "entry_price": fill_price,
                        "stop_loss": signal.stop_loss,
                        "take_profit": signal.take_profit,
                        "opened_at": time.time(),
                    })
                    if active_engine == "NORMAL":
                        self.last_normal_trade_ts = time.time()
                        self.store.set_metric("last_normal_trade_ts", self.last_normal_trade_ts)
                    logger.info(
                        f"[OPENED] {sym} {signal.action} ({active_engine}) | Qty: {order['quantity']} @ {fill_price:.2f} "
                        f"| SL: {signal.stop_loss:.2f} | TP: {signal.take_profit:.2f} | Conf: {signal.confidence:.2f}"
                    )
            except Exception as exc:
                logger.error(f"Order execution failed for {sym}: {exc}")

    def run_forever(self) -&gt; None:
        logger.info(
            f"Starting {self.config.bot_name} | Mode: {self.config.strategy_mode} | "
            f"Paper Trading: {self.config.paper_trading} | Capital: ${self.exchange.get_available_usdt():.2f} USDT"
        )
        while not self.emergency_stopped:
            try:
                self.step()
            except Exception as exc:
                logger.exception(f"Loop error: {exc}")
            time.sleep(self.config.loop_interval_seconds)


if __name__ == "__main__":
    bot_config = BotConfig()
    runner = ATALBotRunner(bot_config)
    runner.run_forever()


