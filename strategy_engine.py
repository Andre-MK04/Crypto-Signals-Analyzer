from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import talib


@dataclass
class StrategyConfig:
    short_ema: int = 9
    long_ema: int = 26
    rsi_window: int = 14
    stoch_k: int = 14
    stoch_d: int = 3
    stoch_oversold: float = 0.20
    stoch_overbought: float = 0.80
    fib_levels: Tuple[float, float, float] = (0.382, 0.5, 0.618)
    fib_window_by_tf: Dict[str, int] = field(default_factory=lambda: {
        "15m": 200,
        "1h": 200,
        "4h": 120,
        "1d": 60,
    })
    fib_prox: float = 0.006
    min_tp_pct_by_tf: Dict[str, float] = field(default_factory=lambda: {
        "4h": 0.006,
        "1d": 0.01,
    })
    min_tp_atr_mult_by_tf: Dict[str, float] = field(default_factory=lambda: {
        "4h": 0.35,
        "1d": 0.50,
    })
    tp_atr_mult_by_tf: Dict[str, float] = field(default_factory=lambda: {
        "4h": 1.0,
        "1d": 1.5,
    })
    sl_atr_mult_by_tf: Dict[str, float] = field(default_factory=lambda: {
        "4h": 1.6,
        "1d": 1.8,
    })
    atr_window: int = 14
    atr_fib_mult_by_tf: Dict[str, float] = field(default_factory=lambda: {
        "4h": 0.25,
        "1d": 0.40,
    })
    atr_mult_by_tf: Dict[str, float] = field(default_factory=lambda: {
        "4h": 1.6,
        "1d": 1.8,
    })
    ema_diff_cap: float = 0.015
    allocation_min_pct: float = 3.0
    allocation_max_pct: float = 20.0
    leverage_max: float = 10.0
    default_timeframe: str = "1d"
    profile: str = "default"


def compute_indicators(df: pd.DataFrame, timeframe: str, config: StrategyConfig) -> pd.DataFrame:
    fib_window = config.fib_window_by_tf.get(timeframe, 120)
    out = df.copy()
    out["ema_short"] = talib.EMA(out["close"], config.short_ema)
    out["ema_long"] = talib.EMA(out["close"], config.long_ema)
    out["rsi"] = talib.RSI(out["close"], config.rsi_window)
    stoch_k, stoch_d = talib.STOCHRSI(
        out["close"],
        timeperiod=config.rsi_window,
        fastk_period=config.stoch_k,
        fastd_period=config.stoch_d,
        fastd_matype=0,
    )
    out["stoch_k"] = stoch_k
    out["stoch_d"] = stoch_d
    out["signal"] = 0.0
    out.loc[out.index[config.long_ema:], "signal"] = np.where(
        out["ema_short"][config.long_ema:] > out["ema_long"][config.long_ema:], 1.0, 0.0
    )
    out["positions"] = out["signal"].diff().fillna(0.0)
    out["atr"] = talib.ATR(out["high"], out["low"], out["close"], config.atr_window)
    out["swing_high"] = out["high"].rolling(fib_window).max()
    out["swing_low"] = out["low"].rolling(fib_window).min()
    out["fib_support"] = np.nan
    out["fib_resist"] = np.nan

    for i in range(len(out)):
        hi = out.at[i, "swing_high"]
        lo = out.at[i, "swing_low"]
        if pd.isna(hi) or pd.isna(lo):
            continue
        rng = hi - lo
        if rng <= 0:
            continue
        support_levels = [hi - rng * lvl for lvl in config.fib_levels]
        resist_levels = [lo + rng * lvl for lvl in config.fib_levels]
        price = out.at[i, "close"]
        if out.at[i, "ema_short"] > out.at[i, "ema_long"]:
            below = [lvl for lvl in support_levels if lvl <= price]
            out.at[i, "fib_support"] = max(below) if below else min(support_levels)
            out.at[i, "fib_resist"] = min(resist_levels)
        elif out.at[i, "ema_short"] < out.at[i, "ema_long"]:
            above = [lvl for lvl in resist_levels if lvl >= price]
            out.at[i, "fib_resist"] = min(above) if above else max(resist_levels)
            out.at[i, "fib_support"] = max(support_levels)

    out["timeframe"] = timeframe
    return out


def compute_bias_confidence(row: pd.Series, config: StrategyConfig) -> Tuple[str, float, Dict[str, Any]]:
    if pd.isna(row.get("ema_short")) or pd.isna(row.get("ema_long")) or pd.isna(row.get("stoch_k")):
        return "NEUTRAL", 0.0, {}

    ema_up = row["ema_short"] > row["ema_long"]
    ema_down = row["ema_short"] < row["ema_long"]
    stoch = (row["stoch_k"] + row["stoch_d"]) / 2.0 if not pd.isna(row.get("stoch_d")) else row["stoch_k"]
    stoch_oversold = (stoch <= config.stoch_oversold) if not pd.isna(stoch) else False
    stoch_overbought = (stoch >= config.stoch_overbought) if not pd.isna(stoch) else False

    fib_hit_long = False
    fib_hit_short = False
    if not pd.isna(row.get("swing_high")) and not pd.isna(row.get("swing_low")) and row["swing_high"] > row["swing_low"]:
        rng = row["swing_high"] - row["swing_low"]
        levels = [row["swing_high"] - rng * lvl for lvl in config.fib_levels]
        levels_rev = [row["swing_low"] + rng * lvl for lvl in config.fib_levels]
        atr = row["atr"] if not pd.isna(row.get("atr")) else 0.0
        tf = row.get("timeframe", config.default_timeframe)
        prox = max(row["close"] * config.fib_prox, atr * config.atr_fib_mult_by_tf.get(tf, 0.25))
        fib_hit_long = any(abs(row["close"] - lvl) <= prox for lvl in levels)
        fib_hit_short = any(abs(row["close"] - lvl) <= prox for lvl in levels_rev)

    a_long = sum([ema_up, stoch_oversold, fib_hit_long]) / 3.0
    a_short = sum([ema_down, stoch_overbought, fib_hit_short]) / 3.0
    a = max(a_long, a_short)

    ema_diff = abs(row["ema_short"] - row["ema_long"]) / row["close"]
    b = min(ema_diff / config.ema_diff_cap, 1.0)
    c = min(abs(stoch - 0.5) * 2.0, 1.0)

    confidence = 0.5 * a + 0.3 * b + 0.2 * c
    confidence = max(0.0, min(1.0, confidence))

    bias = "NEUTRAL"
    if sum([ema_up, stoch_oversold, fib_hit_long]) >= 2:
        bias = "LONG"
    elif sum([ema_down, stoch_overbought, fib_hit_short]) >= 2:
        bias = "SHORT"

    debug = {
        "ema_up": ema_up,
        "ema_down": ema_down,
        "stoch_oversold": stoch_oversold,
        "stoch_overbought": stoch_overbought,
        "fib_hit_long": fib_hit_long,
        "fib_hit_short": fib_hit_short,
        "stoch": stoch,
        "a_long": a_long,
        "a_short": a_short,
        "confidence": confidence,
        "b_ema_dist": b,
        "c_stoch_ext": c,
    }
    return bias, confidence, debug


def compute_levels_at_row(row: pd.Series, bias: str, config: StrategyConfig) -> Dict[str, Any]:
    tf = row.get("timeframe", config.default_timeframe)
    atr = row["atr"] if not pd.isna(row.get("atr")) else None
    ema_short = row.get("ema_short")
    ema_long = row.get("ema_long")
    fib_support = row.get("fib_support")
    fib_resist = row.get("fib_resist")
    price_ref = row.get("close")

    stop_price = None
    tp_price_fib = None
    ema_retouch = None
    tp_source = None
    sl_source = None
    if bias == "LONG":
        if atr is not None:
            stop_price = price_ref - config.atr_mult_by_tf.get(tf, 1.6) * atr
            sl_source = "ATR"
        if not pd.isna(fib_resist):
            tp_price_fib = fib_resist * (1 - config.fib_prox)
        if not pd.isna(ema_long):
            ema_retouch = ema_long * (1 + config.fib_prox)
    elif bias == "SHORT":
        if atr is not None:
            stop_price = price_ref + config.atr_mult_by_tf.get(tf, 1.6) * atr
            sl_source = "ATR"
        if not pd.isna(fib_support):
            tp_price_fib = fib_support * (1 + config.fib_prox)
        if not pd.isna(ema_long):
            ema_retouch = ema_long * (1 - config.fib_prox)

    # robust TP/SL validation + fallback
    tp_price = None
    if atr is not None and price_ref is not None:
        min_dist = max(
            price_ref * config.min_tp_pct_by_tf.get(tf, 0.006),
            atr * config.min_tp_atr_mult_by_tf.get(tf, 0.35),
        )
        if bias == "SHORT":
            if tp_price_fib is not None and tp_price_fib <= price_ref - min_dist:
                tp_price = tp_price_fib
                tp_source = "FIB"
            else:
                tp_price = price_ref - config.tp_atr_mult_by_tf.get(tf, 1.0) * atr
                tp_source = "ATR_FALLBACK"
            if stop_price is None or stop_price <= price_ref + (min_dist / 2.0):
                stop_price = price_ref + config.sl_atr_mult_by_tf.get(tf, 1.6) * atr
                sl_source = "ATR_FALLBACK"
        elif bias == "LONG":
            if tp_price_fib is not None and tp_price_fib >= price_ref + min_dist:
                tp_price = tp_price_fib
                tp_source = "FIB"
            else:
                tp_price = price_ref + config.tp_atr_mult_by_tf.get(tf, 1.0) * atr
                tp_source = "ATR_FALLBACK"
            if stop_price is None or stop_price >= price_ref - (min_dist / 2.0):
                stop_price = price_ref - config.sl_atr_mult_by_tf.get(tf, 1.6) * atr
                sl_source = "ATR_FALLBACK"

    return {
        "ema_short": ema_short,
        "ema_long": ema_long,
        "fib_support": fib_support,
        "fib_resist": fib_resist,
        "atr": atr,
        "stop_price": stop_price,
        "tp_price_fib": tp_price,
        "ema_retouch_level": ema_retouch,
        "tp_source": tp_source,
        "sl_source": sl_source,
    }


def recommend_trade(row: pd.Series, config: StrategyConfig) -> Dict[str, Any]:
    bias, confidence, debug = compute_bias_confidence(row, config)

    direction = "Hold"
    if row.get("signal") == 1.0 and row.get("rsi") is not None and row.get("rsi") >= 50.0 and row.get("positions") != -1.0:
        direction = "Buy"
    elif row.get("signal") == 0.0 and row.get("rsi") is not None and row.get("rsi") <= 50.0 and row.get("positions") == -1.0:
        direction = "Sell"

    if bias == "NEUTRAL":
        direction = "Hold"
    elif bias == "LONG" and direction != "Buy":
        direction = "Hold"
    elif bias == "SHORT" and direction != "Sell":
        direction = "Hold"

    levels = compute_levels_at_row(row, bias, config)

    rationale: List[str] = []
    if debug.get("ema_up"):
        rationale.append("EMA trend up")
    if debug.get("ema_down"):
        rationale.append("EMA trend down")
    if debug.get("stoch_oversold"):
        rationale.append("Stoch oversold")
    if debug.get("stoch_overbought"):
        rationale.append("Stoch overbought")
    if debug.get("fib_hit_long"):
        rationale.append("Fib hit support")
    if debug.get("fib_hit_short"):
        rationale.append("Fib hit resistance")
    if levels.get("atr") is None:
        rationale.append("ATR unavailable")

    allocation_pct = 0.0
    leverage = 0.0
    if bias != "NEUTRAL" and direction != "Hold":
        allocation_pct = config.allocation_min_pct + (config.allocation_max_pct - config.allocation_min_pct) * confidence
        leverage = 1.0 + (confidence ** 2) * (config.leverage_max - 1.0)

    entry_price = row.get("close")
    tp_price = levels["tp_price_fib"]
    sl_price = levels["stop_price"]
    if bias == "LONG":
        if tp_price is not None and entry_price is not None:
            tp_price = max(tp_price, entry_price)
        if sl_price is not None and entry_price is not None:
            sl_price = min(sl_price, entry_price)
    elif bias == "SHORT":
        if tp_price is not None and entry_price is not None:
            tp_price = min(tp_price, entry_price)
        if sl_price is not None and entry_price is not None:
            sl_price = max(sl_price, entry_price)

    if direction == "Hold" or allocation_pct == 0:
        # keep theoretical levels for WATCH state; caller can decide display
        pass

    return {
        "bias": bias,
        "direction": direction,
        "confidence": confidence,
        "allocation_pct": allocation_pct,
        "leverage": leverage,
        "entry_price_reference": entry_price,
        "stop_price": sl_price,
        "take_profit_price": tp_price,
        "ema_retouch_level": levels["ema_retouch_level"],
        "tp_source": levels["tp_source"],
        "sl_source": levels["sl_source"],
        "rationale": rationale,
        "debug_flags": debug,
        "timeframe_used": row.get("timeframe", config.default_timeframe),
    }


def entry_signal(row: pd.Series, config: StrategyConfig) -> Tuple[str, Dict[str, Any]]:
    bias, confidence, debug = compute_bias_confidence(row, config)
    side = None
    if bias == "LONG" and row.get("ema_short") is not None and row.get("ema_long") is not None:
        if row["ema_short"] > row["ema_long"] and row.get("close") is not None and row["close"] > row["ema_short"]:
            side = "LONG"
    elif bias == "SHORT" and row.get("ema_short") is not None and row.get("ema_long") is not None:
        if row["ema_short"] < row["ema_long"] and row.get("close") is not None and row["close"] < row["ema_short"]:
            side = "SHORT"
    return side, {"bias": bias, "confidence": confidence, "debug": debug}


def compute_entry_levels(signal_row: pd.Series, entry_price: float, config: StrategyConfig) -> Dict[str, Any]:
    bias, confidence, debug = compute_bias_confidence(signal_row, config)
    levels = compute_levels_at_row(signal_row, bias, config)
    tp = levels["tp_price_fib"]
    sl = levels["stop_price"]
    if bias == "LONG":
        if tp is not None:
            tp = max(tp, entry_price)
        if sl is not None:
            sl = min(sl, entry_price)
    elif bias == "SHORT":
        if tp is not None:
            tp = min(tp, entry_price)
        if sl is not None:
            sl = max(sl, entry_price)
    return {
        "bias": bias,
        "confidence": confidence,
        "tp_price": tp,
        "sl_price": sl,
        "tp_source": levels["tp_source"],
        "sl_source": levels["sl_source"],
        "ema_retouch_level": levels["ema_retouch_level"],
    }


def evaluate_exit(candle_row: pd.Series, position: Dict[str, Any]) -> Tuple[str, float]:
    high = candle_row.get("high")
    low = candle_row.get("low")
    if high is None or low is None:
        return None, None
    side = position["side"]
    tp = position.get("tp_price")
    sl = position.get("sl_price")
    if tp is None or sl is None:
        return None, None
    if side == "LONG":
        stop_hit = low <= sl
        tp_hit = high >= tp
        if stop_hit:
            return "ATR_STOP", sl
        if tp_hit:
            return "FIB_TARGET", tp
    else:
        stop_hit = high >= sl
        tp_hit = low <= tp
        if stop_hit:
            return "ATR_STOP", sl
        if tp_hit:
            return "FIB_TARGET", tp
    return None, None
