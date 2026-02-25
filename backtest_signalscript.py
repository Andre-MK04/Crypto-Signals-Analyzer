import argparse
from datetime import datetime, timedelta, timezone
import math
import time
import requests
import pandas as pd
from strategy_engine import StrategyConfig, compute_indicators, recommend_trade, compute_entry_levels
from signalscript import watch_pairs, normalize_pair


CONFIG = StrategyConfig()
FEE_PER_SIDE = 0.0015  # 0.15% per side


def fetch_klines(symbol, interval, start_ms, end_ms):
    url = "https://api.binance.com/api/v3/klines"
    out = []
    limit = 1000
    start = start_ms
    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start,
            "endTime": end_ms,
            "limit": limit,
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break
        out.extend(data)
        last_open = data[-1][0]
        next_start = last_open + 1
        if next_start >= end_ms:
            break
        if len(data) < limit:
            break
        start = next_start
        time.sleep(0.2)
    return out


def klines_to_df(klines):
    df = pd.DataFrame(klines, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_base",
        "taker_quote", "ignore"
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df


def compute_state(rec):
    bias = rec.get("bias")
    direction = rec.get("direction")
    if bias == "NEUTRAL":
        return "NEUTRAL"
    if direction == "Hold":
        return "WATCH"
    if (bias == "LONG" and direction == "Buy") or (bias == "SHORT" and direction == "Sell"):
        return "READY"
    return "NEUTRAL"


def fib_levels_from_row(row, config):
    if pd.isna(row.get("swing_high")) or pd.isna(row.get("swing_low")):
        return (None, None, None)
    hi = row["swing_high"]
    lo = row["swing_low"]
    rng = hi - lo
    if rng <= 0:
        return (None, None, None)
    levels = [hi - rng * lvl for lvl in config.fib_levels]
    return (levels[0], levels[1], levels[2])


def backtest_pair(pair, df, tf, start_dt, end_dt):
    df = df.copy()
    df = df[(df["close_time"] >= start_dt) & (df["close_time"] <= end_dt)]
    df = df.dropna(subset=["ema_short", "ema_long", "stoch_k", "atr"])
    trades = []
    events = []
    equity = 1.0
    open_trade = None
    pending = None

    prev_state = None
    for i in range(len(df) - 1):
        row = df.iloc[i]
        rec = recommend_trade(row, CONFIG)
        # BTC aggressive profile sizing
        if pair == "BTC/USDC":
            if rec.get("bias") == "NEUTRAL":
                state = "NEUTRAL"
            elif rec.get("direction") == "Hold":
                state = "WATCH"
            elif (rec.get("bias") == "LONG" and rec.get("direction") == "Buy") or (rec.get("bias") == "SHORT" and rec.get("direction") == "Sell"):
                state = "READY"
            else:
                state = "NEUTRAL"
            if state == "READY":
                rec["leverage"] = 10.0 if rec.get("confidence", 0) >= 0.85 else 5.0
                rec["allocation_pct"] = min(30.0, max(5.0, 10.0 + 50.0 * (rec.get("confidence", 0) - 0.6)))
            else:
                rec["leverage"] = 0.0
                rec["allocation_pct"] = 0.0
        rec_state = compute_state(rec)

        if rec_state != prev_state:
            events.append({
                "pair": pair,
                "timeframe": tf,
                "time": row["close_time"],
                "state": rec_state,
                "bias": rec.get("bias"),
                "direction": rec.get("direction"),
                "price": row["close"],
                "confidence": rec.get("confidence"),
            })
        prev_state = rec_state

        # Promote pending to entry on next candle open
        if pending is not None and i == pending["entry_index"]:
            entry_row = df.iloc[i]
            entry_price = entry_row["open"]
            levels = compute_entry_levels(pending["signal_row"], entry_price, CONFIG)
            open_trade = {
                "side": pending["side"],
                "entry_time": entry_row["open_time"],
                "entry_price": entry_price,
                "tp_price": levels["tp_price"],
                "sl_price": levels["sl_price"],
                "tp_source": levels["tp_source"],
                "sl_source": levels["sl_source"],
                "ema_retouch_level": levels["ema_retouch_level"],
                "allocation_pct": pending["allocation_pct"],
                "leverage": pending["leverage"],
                "confidence": pending["confidence"],
                "rationale": pending["rationale"],
                "entry_state": pending["state"],
                "entry_bias": pending["bias"],
                "entry_direction": pending["direction"],
                "ema_short_entry": pending["ema_short_entry"],
                "ema_long_entry": pending["ema_long_entry"],
                "rsi_entry": pending["rsi_entry"],
                "stoch_entry": pending["stoch_entry"],
                "atr_entry": pending["atr_entry"],
                "swing_high_entry": pending["swing_high_entry"],
                "swing_low_entry": pending["swing_low_entry"],
                "fib_382": pending["fib_382"],
                "fib_5": pending["fib_5"],
                "fib_618": pending["fib_618"],
                "fib_support_entry": pending["fib_support_entry"],
                "fib_resist_entry": pending["fib_resist_entry"],
                "fib_hit_long_entry": pending["fib_hit_long_entry"],
                "fib_hit_short_entry": pending["fib_hit_short_entry"],
            }
            # BTC aggressive staged exits
            if pair == "BTC/USDC":
                atr = open_trade["atr_entry"]
                if atr:
                    if open_trade["side"] == "LONG":
                        open_trade["tp1"] = entry_price + 1.0 * atr
                        open_trade["tp2"] = entry_price + 2.0 * atr
                        open_trade["sl_price"] = entry_price - (1.5 if tf == "4h" else 1.8) * atr
                    else:
                        open_trade["tp1"] = entry_price - 1.0 * atr
                        open_trade["tp2"] = entry_price - 2.0 * atr
                        open_trade["sl_price"] = entry_price + (1.5 if tf == "4h" else 1.8) * atr
                    open_trade["trail_mult"] = 1.2
                    open_trade["remaining"] = 1.0
                    open_trade["tp1_hit"] = False
                    open_trade["tp2_hit"] = False
                    open_trade["highest_high"] = entry_price
                    open_trade["lowest_low"] = entry_price
            pending = None

        if open_trade is None:
            if rec_state == "READY":
                side = "LONG" if rec["bias"] == "LONG" else "SHORT"
                pending = {
                    "side": side,
                    "signal_row": row,
                    "entry_index": i + 1,
                    "allocation_pct": rec.get("allocation_pct", 0) / 100.0,
                    "leverage": rec.get("leverage", 0),
                    "confidence": rec.get("confidence", 0),
                    "rationale": rec.get("rationale", []),
                    "state": rec_state,
                    "bias": rec.get("bias"),
                    "direction": rec.get("direction"),
                    "ema_short_entry": row.get("ema_short"),
                    "ema_long_entry": row.get("ema_long"),
                    "rsi_entry": row.get("rsi"),
                    "stoch_entry": (row.get("stoch_k") + row.get("stoch_d")) / 2.0 if not pd.isna(row.get("stoch_d")) else row.get("stoch_k"),
                    "atr_entry": row.get("atr"),
                    "swing_high_entry": row.get("swing_high"),
                    "swing_low_entry": row.get("swing_low"),
                    "fib_382": fib_levels_from_row(row, CONFIG)[0],
                    "fib_5": fib_levels_from_row(row, CONFIG)[1],
                    "fib_618": fib_levels_from_row(row, CONFIG)[2],
                    "fib_support_entry": row.get("fib_support"),
                    "fib_resist_entry": row.get("fib_resist"),
                    "fib_hit_long_entry": rec.get("debug_flags", {}).get("fib_hit_long"),
                    "fib_hit_short_entry": rec.get("debug_flags", {}).get("fib_hit_short"),
                }
            continue

        # Exit checks
        high = row["high"]
        low = row["low"]
        if pair == "BTC/USDC" and open_trade.get("remaining") is not None:
            # update trail
            if open_trade["side"] == "LONG":
                open_trade["highest_high"] = max(open_trade["highest_high"], high)
                trail = open_trade["highest_high"] - open_trade["trail_mult"] * open_trade["atr_entry"]
            else:
                open_trade["lowest_low"] = min(open_trade["lowest_low"], low)
                trail = open_trade["lowest_low"] + open_trade["trail_mult"] * open_trade["atr_entry"]

            # TP1
            if not open_trade["tp1_hit"]:
                hit = high >= open_trade["tp1"] if open_trade["side"] == "LONG" else low <= open_trade["tp1"]
                if hit:
                    open_trade["tp1_hit"] = True
                    size_pct = 0.35
                    pnl = _calc_pnl(open_trade, open_trade["tp1"], size_pct)
                    equity_before = equity
                    equity += pnl
                    trades.append(_trade_row(pair, tf, open_trade, row["close_time"], open_trade["tp1"], "TP1", size_pct, pnl, equity_before, equity))
                    # move SL to breakeven
                    open_trade["sl_price"] = open_trade["entry_price"]
                    open_trade["remaining"] -= size_pct

            # TP2
            if open_trade["remaining"] > 0 and not open_trade["tp2_hit"]:
                hit = high >= open_trade["tp2"] if open_trade["side"] == "LONG" else low <= open_trade["tp2"]
                if hit:
                    open_trade["tp2_hit"] = True
                    size_pct = 0.35
                    pnl = _calc_pnl(open_trade, open_trade["tp2"], size_pct)
                    equity_before = equity
                    equity += pnl
                    trades.append(_trade_row(pair, tf, open_trade, row["close_time"], open_trade["tp2"], "TP2", size_pct, pnl, equity_before, equity))
                    open_trade["remaining"] -= size_pct

            # Trail / SL
            if open_trade["remaining"] > 0:
                sl_hit = low <= open_trade["sl_price"] if open_trade["side"] == "LONG" else high >= open_trade["sl_price"]
                trail_hit = low <= trail if open_trade["side"] == "LONG" else high >= trail
                if sl_hit or trail_hit:
                    size_pct = open_trade["remaining"]
                    exit_price = open_trade["sl_price"] if sl_hit else trail
                    pnl = _calc_pnl(open_trade, exit_price, size_pct)
                    equity_before = equity
                    equity += pnl
                    trades.append(_trade_row(pair, tf, open_trade, row["close_time"], exit_price, "SL" if sl_hit else "TRAIL", size_pct, pnl, equity_before, equity))
                    open_trade = None
            continue

        # Default single TP/SL
        tp = open_trade["tp_price"]
        sl = open_trade["sl_price"]
        exit_reason = None
        exit_price = None
        if tp is not None and sl is not None:
            if open_trade["side"] == "LONG":
                if low <= sl:
                    exit_reason = "SL"
                    exit_price = sl
                elif high >= tp:
                    exit_reason = "TP"
                    exit_price = tp
            else:
                if high >= sl:
                    exit_reason = "SL"
                    exit_price = sl
                elif low <= tp:
                    exit_reason = "TP"
                    exit_price = tp

        if exit_reason:
            equity_before = equity
            pnl = _calc_pnl(open_trade, exit_price, 1.0)
            equity += pnl
            trades.append(_trade_row(pair, tf, open_trade, row["close_time"], exit_price, exit_reason, 1.0, pnl, equity_before, equity))
            open_trade = None

    return trades, events, equity


def summarize(trades):
    if not trades:
        return {"trades": 0, "win_rate": 0, "roi": 0, "avg_duration": 0, "max_dd": 0}
    wins = [t for t in trades if t["pnl_amount"] > 0]
    roi = (trades[-1]["equity_after"] - trades[0]["equity_before"]) / trades[0]["equity_before"] * 100.0
    durations = [t["bars_held"] for t in trades]
    # max drawdown
    eq = [t["equity_after"] for t in trades]
    peak = eq[0]
    max_dd = 0
    for v in eq:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) * 100.0,
        "roi": roi,
        "avg_duration": sum(durations) / len(durations),
        "max_dd": max_dd * 100.0,
    }

def _calc_pnl(trade, exit_price, size_pct):
    allocation = trade["allocation_pct"]
    notional = 1.0 * allocation
    effective_notional = notional * trade["leverage"]
    move = (exit_price - trade["entry_price"]) / trade["entry_price"]
    if trade["side"] == "SHORT":
        move = -move
    gross = effective_notional * move * size_pct
    fees = effective_notional * size_pct * FEE_PER_SIDE * 2
    return gross - fees


def _trade_row(pair, tf, trade, exit_time, exit_price, exit_reason, size_pct, pnl, equity_before, equity_after):
    bar_seconds = 4 * 3600 if tf == "4h" else 24 * 3600
    bars_held = int((exit_time - trade["entry_time"]).total_seconds() // bar_seconds) if exit_time else 0
    return {
        "pair": pair,
        "timeframe": tf,
        "entry_time": trade["entry_time"],
        "entry_price": trade["entry_price"],
        "entry_state": trade["entry_state"],
        "entry_bias": trade["entry_bias"],
        "entry_direction": trade["entry_direction"],
        "entry_confidence": trade["confidence"],
        "entry_allocation_pct": trade["allocation_pct"] * 100.0,
        "entry_leverage": trade["leverage"],
        "entry_rationale": ";".join(trade["rationale"]),
        "ema_short_entry": trade["ema_short_entry"],
        "ema_long_entry": trade["ema_long_entry"],
        "rsi_entry": trade["rsi_entry"],
        "stoch_entry": trade["stoch_entry"],
        "atr_entry": trade["atr_entry"],
        "swing_high_entry": trade["swing_high_entry"],
        "swing_low_entry": trade["swing_low_entry"],
        "fib_0.382": trade["fib_382"],
        "fib_0.5": trade["fib_5"],
        "fib_0.618": trade["fib_618"],
        "fib_support_entry": trade["fib_support_entry"],
        "fib_resist_entry": trade["fib_resist_entry"],
        "fib_hit_long_entry": trade["fib_hit_long_entry"],
        "fib_hit_short_entry": trade["fib_hit_short_entry"],
        "tp_price_entry": trade.get("tp_price"),
        "sl_price_entry": trade.get("sl_price"),
        "ema_retouch_level_entry": trade.get("ema_retouch_level"),
        "tp_source": trade.get("tp_source"),
        "sl_source": trade.get("sl_source"),
        "exit_time": exit_time,
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "size_pct": size_pct,
        "bars_held": bars_held,
        "gross_return_pct": ((exit_price - trade["entry_price"]) / trade["entry_price"] * 100.0) * (1 if trade["side"] == "LONG" else -1),
        "net_return_pct": (pnl / (equity_before + 1e-12)) * 100.0,
        "pnl_amount": pnl,
        "equity_before": equity_before,
        "equity_after": equity_after,
    }




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--tfs", nargs="+", default=["4h", "1d"])
    args = parser.parse_args()

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)

    for tf in args.tfs:
        all_trades = []
        all_events = []
        print(f"=== Backtest (signalscript parity) {tf} ===")
        for pair in watch_pairs:
            pair = normalize_pair(pair)
            symbol = pair.replace("/", "")
            # warmup window
            fib_window = CONFIG.fib_window_by_tf.get(tf, 120)
            required_bars = max(CONFIG.long_ema * 5, fib_window + 50, CONFIG.rsi_window * 10)
            sec_per_bar = 4 * 3600 if tf == "4h" else 24 * 3600
            required_days = math.ceil(required_bars * sec_per_bar / 86400)
            lookback_days = max(60, required_days)
            lookback_start = end - timedelta(days=lookback_days)
            lookback_start_ms = int(lookback_start.timestamp() * 1000)

            klines = fetch_klines(symbol, tf, lookback_start_ms, end_ms)
            if not klines:
                continue
            df = klines_to_df(klines)
            df = compute_indicators(df, tf, CONFIG)
            trades, events, equity = backtest_pair(pair, df, tf, start, end)
            all_trades.extend(trades)
            all_events.extend(events)
            stats = summarize(trades)
            print(f"{pair} trades={stats['trades']} win_rate={stats['win_rate']:.1f}% roi={stats['roi']:.2f}% max_dd={stats['max_dd']:.2f}% avg_bars={stats['avg_duration']:.2f}")

        if all_trades:
            pd.DataFrame(all_trades).to_csv(f"backtest_trades_signalscript_{tf}.csv", index=False)
        if all_events:
            pd.DataFrame(all_events).to_csv(f"backtest_events_{tf}.csv", index=False)

        if all_trades:
            rois = []
            for p in set([t["pair"] for t in all_trades]):
                t = [x for x in all_trades if x["pair"] == p]
                if t:
                    rois.append((t[-1]["equity_after"] - t[0]["equity_before"]) / t[0]["equity_before"] * 100.0)
            total_trades = len(all_trades)
            win_rate = len([t for t in all_trades if t["pnl_amount"] > 0]) / total_trades * 100.0
            avg_roi = sum(rois) / len(rois) if rois else 0
            median_roi = sorted(rois)[len(rois)//2] if rois else 0
            print(f"OVERALL {tf}: trades={total_trades} win_rate={win_rate:.1f}% avg_roi={avg_roi:.2f}% median_roi={median_roi:.2f}%")

    # parity check (latest BTC/USDC)
    pair = normalize_pair("BTC/USDC")
    symbol = pair.replace("/", "")
    klines = fetch_klines(symbol, "1d", start_ms, end_ms)
    if klines:
        df = klines_to_df(klines)
        df = compute_indicators(df, "1d", CONFIG)
        row = df.dropna(subset=["ema_short", "ema_long", "stoch_k", "atr"]).iloc[-1]
        rec = recommend_trade(row, CONFIG)
        print("PARITY BTC/USDC 1d:", rec)


if __name__ == "__main__":
    main()
