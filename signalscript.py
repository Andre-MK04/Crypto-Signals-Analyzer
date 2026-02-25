import json
import requests, threading, time, os
import numpy as np
from datetime import datetime, timezone, timedelta
import pandas as pd
from db import Session, Signals, Positions, PaperPosition, PaperTrade, PaperPortfolio
from flask import Flask, jsonify, request
from sqlalchemy.orm import scoped_session
from strategy_engine import StrategyConfig, compute_indicators, recommend_trade, entry_signal, compute_entry_levels, evaluate_exit
from alerts import alert_check_and_send
import paper_sim

app = Flask(__name__)
REFRESH_SECONDS = 60

symbols = []
pair_labels = {}
watch_symbols = set()
api = "https://api.binance.com/api/v3/ticker/price"
sList = requests.get(api).json()

watch_pairs = [
    "BTC/USDC",
    "ETH/USDC",
    "ADA/USDC",
    "SOL/USDC",
    "XRP/USDC",
    "LTC/USDC",
    "SUI/USDC",
    "ETH/BTC",
    "ADA/BTC",
    "SOL/BTC",
]
QUOTE_ASSETS = ["USDC", "USDT", "BTC", "ETH"]

def normalize_pair(symbol: str) -> str:
    s = symbol.replace(" ", "").upper()
    if "/" in s:
        return s
    for q in QUOTE_ASSETS:
        if s.endswith(q) and len(s) > len(q):
            base = s[:-len(q)]
            return f"{base}/{q}"
    return s
available = {x["symbol"] for x in sList if "symbol" in x}
for pair in watch_pairs:
    pair = normalize_pair(pair)
    symbol = pair.replace("/", "")
    if symbol in available:
        symbols.append(symbol)
        pair_labels[symbol] = pair
        watch_symbols.add(symbol)

CONFIG = StrategyConfig()
TIMEFRAMES = ["1d", "4h"]
TOP_N = 3
PROFILE = "btc_aggressive"
BTC_PROFILE_PAIR = "BTC/USDC"
TRAIL_ATR_MULT = 1.2
SL_ATR_MULT_BY_TF = {"4h": 1.5, "1d": 1.8}
MAX_POSITIONS = 3
CAPITAL_BUDGET_PCT = 30.0
MIN_CONF_FOR_ALLOC = 0.80
PAIR_ALLOC_CAPS = {
    "BTC/USDC": 30.0,
    "ETH/USDC": 25.0,
    "SOL/USDC": 25.0,
}

latest_recs = {}
PAPER_START_EQUITY = 1000.0
EQUITY_CACHE_TTL = 300
_equity_cache = {}
_market_cache = {"ts": 0, "data": {}}
MARKET_CACHE_TTL = 300


def allocate_positions(recs_by_symbol, capital_budget_pct=30.0, max_positions=3, min_conf=0.80):
    actionable = []
    for sym, rec in recs_by_symbol.items():
        if rec.get("bias") == "LONG" and rec.get("direction") == "Buy":
            actionable.append((sym, rec))
        elif rec.get("bias") == "SHORT" and rec.get("direction") == "Sell":
            actionable.append((sym, rec))
    # dynamic min confidence based on volatility (ATR/price)
    filtered = []
    for s, r in actionable:
        price = r.get("price") or r.get("entry_price_reference")
        atr = r.get("atr")
        vol = (atr / price) if (atr is not None and price) else 0.0
        dyn_min = max(0.75, min(0.90, min_conf + vol * 5.0))
        r["min_conf_used"] = dyn_min
        if (r.get("confidence") or 0) >= dyn_min:
            filtered.append((s, r))
    actionable = filtered
    actionable.sort(key=lambda x: x[1].get("confidence") or 0, reverse=True)
    selected = actionable[:max_positions]
    sum_conf = sum((r.get("confidence") or 0) for _, r in selected)

    # default zero
    for _, rec in recs_by_symbol.items():
        rec["allocation_pct"] = 0.0
        rec["leverage"] = 0.0
        rec["selected_for_alloc"] = False

    for sym, rec in selected:
        conf = rec.get("confidence") or 0.0
        if sum_conf <= 0:
            weight = 0
        else:
            weight = conf / sum_conf
        alloc = capital_budget_pct * weight
        cap = PAIR_ALLOC_CAPS.get(rec.get("pair") or rec.get("pair_norm"), 30.0)
        alloc = max(2.0, min(alloc, cap))
        leverage = 1.0 + ((conf - min_conf) / max(1e-6, (1.0 - min_conf))) * (CONFIG.leverage_max - 1.0)
        leverage = max(1.0, min(CONFIG.leverage_max, leverage))
        leverage = round(leverage, 1)

        entry = rec.get("entry_price_reference") or rec.get("price")
        sl = rec.get("stop_price")
        if entry and sl:
            risk_perc = abs(entry - sl) / entry
            if risk_perc < 0.003 and leverage > 3.0:
                leverage = 3.0
            if risk_perc > 0.05:
                alloc = max(2.0, alloc * 0.5)

        rec["allocation_pct"] = alloc
        rec["leverage"] = leverage
        rec["selected_for_alloc"] = True


def _parse_range_param(range_str: str):
    if not range_str:
        return None
    s = range_str.strip().lower()
    if s.endswith("d"):
        return timedelta(days=int(s[:-1]))
    if s.endswith("w"):
        return timedelta(weeks=int(s[:-1]))
    if s.endswith("m"):
        return timedelta(days=int(s[:-1]) * 30)
    if s.endswith("y"):
        return timedelta(days=int(s[:-1]) * 365)
    if s == "all":
        return "all"
    return None


def _bucket_starts(start_dt: datetime, end_dt: datetime, resolution: str):
    buckets = []
    cur = start_dt
    if resolution == "1h":
        while cur <= end_dt:
            buckets.append(cur)
            cur = cur + timedelta(hours=1)
    elif resolution == "1wk":
        while cur <= end_dt:
            buckets.append(cur)
            cur = cur + timedelta(weeks=1)
    else:
        while cur <= end_dt:
            buckets.append(cur)
            cur = cur + timedelta(days=1)
    return buckets


def _max_drawdown(points):
    peak = None
    max_dd = 0.0
    for p in points:
        eq = p["equity"]
        if peak is None or eq > peak:
            peak = eq
        if peak and peak > 0:
            dd = (peak - eq) / peak
            max_dd = max(max_dd, dd)
    return max_dd * 100.0


def _to_aware(dt: datetime) -> datetime:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _align_start(dt: datetime, resolution: str):
    if resolution == "1h":
        return dt.replace(minute=0, second=0, microsecond=0)
    if resolution == "1wk":
        # align to Monday 00:00 UTC
        start = dt - timedelta(days=dt.weekday())
        return start.replace(hour=0, minute=0, second=0, microsecond=0)
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def _bucket_end(start: datetime, resolution: str):
    if resolution == "1h":
        return start + timedelta(hours=1)
    if resolution == "1wk":
        return start + timedelta(weeks=1)
    return start + timedelta(days=1)


def build_equity_series(session, start_dt, end_dt, resolution="1d", initial_equity=PAPER_START_EQUITY):
    start_dt = _to_aware(start_dt)
    end_dt = _to_aware(end_dt)
    start_dt = _align_start(start_dt, resolution)
    trades = session.query(PaperTrade).filter(PaperTrade.exit_time <= end_dt).order_by(PaperTrade.exit_time.asc()).all()
    equity = initial_equity
    # warmup trades before start
    for t in trades:
        exit_time = _to_aware(t.exit_time)
        if exit_time and exit_time < start_dt and t.pnl_amount is not None:
            equity += t.pnl_amount
    buckets = _bucket_starts(start_dt, end_dt, resolution)
    points = []
    trade_idx = 0
    trade_events = []
    for i, bstart in enumerate(buckets):
        bend = _bucket_end(bstart, resolution)
        trades_in_bucket = 0
        while trade_idx < len(trades):
            t = trades[trade_idx]
            exit_time = _to_aware(t.exit_time)
            if not exit_time or exit_time < start_dt:
                trade_idx += 1
                continue
            if exit_time <= bend:
                if t.pnl_amount is not None:
                    equity += t.pnl_amount
                trades_in_bucket += 1
                trade_events.append({
                    "time": exit_time.isoformat(),
                    "pnl": t.pnl_amount,
                    "pair": t.pair,
                    "reason": t.exit_reason,
                })
                trade_idx += 1
            else:
                break
        points.append({
            "time": bend.isoformat(),
            "equity": round(equity, 2),
            "unrealized": 0.0,
            "cum_pnl": round(equity - initial_equity, 2),
            "trades": trades_in_bucket,
        })
    summary = {
        "equity": round(equity, 2),
        "roi_pct": round(((equity - initial_equity) / initial_equity) * 100.0, 3) if initial_equity else 0.0,
        "win_rate_pct": 0.0,
        "max_drawdown_pct": round(_max_drawdown(points), 3),
        "trades": len([t for t in trades if t.exit_time and start_dt <= _to_aware(t.exit_time) <= end_dt]),
    }
    wins = 0
    losses = 0
    for t in trades:
        if t.exit_time and start_dt <= _to_aware(t.exit_time) <= end_dt and t.net_return_pct is not None:
            if t.net_return_pct >= 0:
                wins += 1
            else:
                losses += 1
    total = wins + losses
    summary["win_rate_pct"] = round((wins / total) * 100.0, 2) if total else 0.0
    return points, summary, trade_events

def _fetch_klines(symbol, interval, limit, start_time=None):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time is not None:
        params["startTime"] = start_time
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _fetch_klines_history(symbol, interval, max_candles=10000):
    all_klines = []
    start_time = 0
    while True:
        batch = _fetch_klines(symbol, interval, 1000, start_time=start_time)
        if not batch:
            break
        all_klines.extend(batch)
        if len(batch) < 1000:
            break
        if len(all_klines) >= max_candles:
            all_klines = all_klines[:max_candles]
            break
        start_time = batch[-1][0] + 1
    return all_klines


def _klines_to_df(klines):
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


def _fetch_ticker_price(symbol):
    url = "https://api.binance.com/api/v3/ticker/price"
    try:
        resp = requests.get(url, params={"symbol": symbol}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        return float(data["price"])
    except Exception:
        return None


def _append_live_log(row):
    path = 'live_trades_log.csv'
    header = [
        'pair','timeframe','event','side','signal_time','entry_time','entry_price',
        'exit_time','exit_price','tp','sl','tp_source','sl_source','reason'
    ]
    exists = os.path.exists(path)
    with open(path, 'a') as f:
        if not exists:
            f.write(','.join(header) + '\n')
        f.write(','.join([str(row.get(h, '')) for h in header]) + '\n')


def run_scan_once():
    session = Session()
    recs_by_symbol = {}
    scan_ts = datetime.now(timezone.utc)
    for symbol in symbols:
        pair = normalize_pair(pair_labels.get(symbol, symbol))
        live_price = _fetch_ticker_price(symbol)
        per_tf_recs = []
        active_pos = None

        for tf in TIMEFRAMES:
            required = max(CONFIG.fib_window_by_tf.get(tf, 120) + 50, CONFIG.long_ema * 5, CONFIG.rsi_window * 10)
            limit = min(1000, max(required, 200))
            klines = _fetch_klines(symbol, tf, limit)
            if not klines:
                continue
            df = _klines_to_df(klines)
            df = compute_indicators(df, tf, CONFIG)
            df_valid = df.dropna(subset=["ema_short", "ema_long", "stoch_k", "atr"])
            if df_valid.empty:
                continue
            row = df_valid.iloc[-1]
            rec = recommend_trade(row, CONFIG)
            rec["timeframe_used"] = tf
            rec["price"] = live_price if live_price is not None else row["close"]
            rec["signal"] = row["signal"]
            rec["fib_support"] = row.get("fib_support")
            rec["fib_resist"] = row.get("fib_resist")
            rec["atr"] = row.get("atr")
            rec["profile"] = "default"
            rec["pair"] = pair

            # BTC Aggressive profile overrides sizing and staged TP/SL levels
            pair_norm = normalize_pair(pair_labels.get(symbol, symbol))
            if pair_norm == BTC_PROFILE_PAIR:
                rec["profile"] = PROFILE
                # state from bias+direction
                if rec["bias"] == "NEUTRAL":
                    state = "NEUTRAL"
                elif rec["direction"] == "Hold":
                    state = "WATCH"
                elif (rec["bias"] == "LONG" and rec["direction"] == "Buy") or (rec["bias"] == "SHORT" and rec["direction"] == "Sell"):
                    state = "READY"
                else:
                    state = "NEUTRAL"
                if state == "READY":
                    if rec["confidence"] >= 0.85:
                        rec["leverage"] = 10.0
                    else:
                        rec["leverage"] = 5.0
                    rec["allocation_pct"] = min(30.0, max(5.0, 10.0 + 50.0 * (rec["confidence"] - 0.6)))

                # staged TP/SL levels (theoretical if WATCH)
                atr = rec.get("atr")
                price_ref = rec.get("price")
                if atr is not None and price_ref is not None:
                    if rec["bias"] == "LONG":
                        rec["tp1"] = price_ref + 1.0 * atr
                        rec["tp2"] = price_ref + 2.0 * atr
                        rec["stop_price"] = price_ref - SL_ATR_MULT_BY_TF.get(tf, 1.8) * atr
                    elif rec["bias"] == "SHORT":
                        rec["tp1"] = price_ref - 1.0 * atr
                        rec["tp2"] = price_ref - 2.0 * atr
                        rec["stop_price"] = price_ref + SL_ATR_MULT_BY_TF.get(tf, 1.8) * atr
                    else:
                        rec["tp1"] = None
                        rec["tp2"] = None
                else:
                    rec["tp1"] = None
                    rec["tp2"] = None
            if "tp1" not in rec:
                rec["tp1"] = None
                rec["tp2"] = None
            rec["trail"] = None

            # State for downstream (paper sim + UI)
            if rec["bias"] == "NEUTRAL":
                rec["state"] = "NEUTRAL"
            elif rec["direction"] == "Hold":
                rec["state"] = "WATCH"
            elif (rec["bias"] == "LONG" and rec["direction"] == "Buy") or (rec["bias"] == "SHORT" and rec["direction"] == "Sell"):
                rec["state"] = "READY"
            else:
                rec["state"] = "NEUTRAL"

            per_tf_recs.append(rec)

            if os.getenv("DEBUG_CONF") == "1":
                dbg = rec.get("debug_flags") or {}
                print(
                    "[conf]",
                    pair,
                    tf,
                    "bias",
                    rec.get("bias"),
                    "conf",
                    rec.get("confidence"),
                    "a_long",
                    dbg.get("a_long"),
                    "a_short",
                    dbg.get("a_short"),
                    "b",
                    dbg.get("b_ema_dist"),
                    "c",
                    dbg.get("c_stoch_ext"),
                    "ema_up",
                    dbg.get("ema_up"),
                    "ema_down",
                    dbg.get("ema_down"),
                    "stoch_os",
                    dbg.get("stoch_oversold"),
                    "stoch_ob",
                    dbg.get("stoch_overbought"),
                    "fib_long",
                    dbg.get("fib_hit_long"),
                    "fib_short",
                    dbg.get("fib_hit_short"),
                )

            # Position tracking
            active = session.query(Positions).filter_by(pair=pair, timeframe=tf, state='ACTIVE').first()
            pending = session.query(Positions).filter_by(pair=pair, timeframe=tf, state='PENDING').first()

            # Exit if active
            if active is not None:
                exit_reason, exit_price = evaluate_exit(row, {
                    'side': active.side,
                    'tp_price': active.tp_price,
                    'sl_price': active.sl_price,
                })
                if exit_reason:
                    active.state = 'CLOSED'
                    active.exit_time = row.get('close_time')
                    active.exit_price = exit_price
                    active.exit_reason = exit_reason
                    active.last_update = datetime.now(timezone.utc)
                    _append_live_log({
                        'pair': pair,
                        'timeframe': tf,
                        'event': 'EXIT',
                        'side': active.side,
                        'signal_time': active.signal_time,
                        'entry_time': active.entry_time,
                        'entry_price': active.entry_price,
                        'exit_time': active.exit_time,
                        'exit_price': exit_price,
                        'tp': active.tp_price,
                        'sl': active.sl_price,
                        'tp_source': active.tp_source,
                        'sl_source': active.sl_source,
                        'reason': exit_reason,
                    })
                else:
                    active.last_update = datetime.now(timezone.utc)
                    active_pos = active

            # Promote pending to active on next candle
            if active is None and pending is not None:
                signal_time = pending.signal_time
                if signal_time is not None and signal_time.tzinfo is None:
                    signal_time = signal_time.replace(tzinfo=timezone.utc)
                if row.get('open_time') is not None and signal_time is not None and row['open_time'] > signal_time:
                    signal_row = df[df['close_time'] == pending.signal_time]
                    if not signal_row.empty:
                        signal_row = signal_row.iloc[-1]
                    else:
                        signal_row = row
                    levels = compute_entry_levels(signal_row, row['open'], CONFIG)
                    pending.state = 'ACTIVE'
                    pending.entry_time = row['open_time']
                    pending.entry_price = row['open']
                    pending.tp_price = levels['tp_price']
                    pending.sl_price = levels['sl_price']
                    pending.tp_source = levels['tp_source']
                    pending.sl_source = levels['sl_source']
                    pending.last_update = datetime.now(timezone.utc)
                    _append_live_log({
                        'pair': pair,
                        'timeframe': tf,
                        'event': 'ENTRY',
                        'side': pending.side,
                        'signal_time': pending.signal_time,
                        'entry_time': pending.entry_time,
                        'entry_price': pending.entry_price,
                        'tp': pending.tp_price,
                        'sl': pending.sl_price,
                        'tp_source': pending.tp_source,
                        'sl_source': pending.sl_source,
                    })
                    active_pos = pending

            # Create pending signal if none
            if active is None and pending is None:
                side, meta = entry_signal(row, CONFIG)
                if side:
                    pending = Positions(
                        pair=pair,
                        timeframe=tf,
                        side=side,
                        state='PENDING',
                        signal_time=row.get('close_time'),
                        last_update=datetime.now(timezone.utc),
                    )
                    session.add(pending)
                    _append_live_log({
                        'pair': pair,
                        'timeframe': tf,
                        'event': 'SIGNAL',
                        'side': side,
                        'signal_time': pending.signal_time,
                        'tp': rec['take_profit_price'],
                        'sl': rec['stop_price'],
                        'tp_source': rec.get('tp_source'),
                        'sl_source': rec.get('sl_source'),
                    })

        # Choose display record
        display = None
        if active_pos is not None:
            display = {
                'bias': active_pos.side,
                'direction': 'Buy' if active_pos.side == 'LONG' else 'Sell',
                'confidence': 1.0,
                'allocation_pct': 0.0,
                'leverage': 0.0,
                'take_profit_price': active_pos.tp_price,
                'stop_price': active_pos.sl_price,
                'tp_source': active_pos.tp_source,
                'sl_source': active_pos.sl_source,
                'ema_retouch_level': None,
                'rationale': ['Active position'],
                'timeframe_used': active_pos.timeframe,
                'price': live_price,
                'signal': 0,
                'state': 'ACTIVE',
            }
        elif per_tf_recs:
            display = max(per_tf_recs, key=lambda r: r['confidence'])

        if display:
            recs_by_symbol[symbol] = display

    allocate_positions(recs_by_symbol, CAPITAL_BUDGET_PCT, MAX_POSITIONS, MIN_CONF_FOR_ALLOC)

    # Paper trading simulation layer (after allocation)
    for symbol, rec in recs_by_symbol.items():
        pair = normalize_pair(pair_labels.get(symbol, symbol))
        tf = rec.get("timeframe_used")
        if not tf:
            print("[paper] skip", pair, "tf_missing")
            continue
        try:
            result = paper_sim.update_position(session, pair, tf, rec, rec.get("price"), scan_ts)
            if os.getenv("DEBUG_PAPER") == "1":
                reason = result.get("reason") if isinstance(result, dict) else None
                print(
                    "[paper]",
                    pair,
                    tf,
                    "sel",
                    rec.get("selected_for_alloc"),
                    "alloc",
                    rec.get("allocation_pct"),
                    "lev",
                    rec.get("leverage"),
                    "dir",
                    rec.get("direction"),
                    "bias",
                    rec.get("bias"),
                    "state",
                    rec.get("state"),
                    "evt",
                    result.get("event") if isinstance(result, dict) else None,
                    "reason",
                    reason,
                )
        except Exception as e:
            print("paper sim error:", e)

    ranked = [
        (sym, rec) for sym, rec in recs_by_symbol.items()
        if rec['bias'] != 'NEUTRAL' and rec.get('direction') != 'Hold'
    ]
    ranked.sort(key=lambda x: x[1]['confidence'], reverse=True)
    top_set = {sym for sym, _ in ranked[:TOP_N]}

    for symbol, rec in recs_by_symbol.items():
        pair = normalize_pair(pair_labels.get(symbol, symbol))
        setup = session.query(Signals).filter_by(pair=pair, timeframe=rec['timeframe_used']).first()
        if setup is None:
            setup = Signals(pair=pair, timeframe=rec['timeframe_used'])
            session.add(setup)
        setup.pair = pair
        setup.price = str(f"{(rec['price'] or 0):.8f}")
        setup.signal = int(rec.get('signal', 0))
        setup.direction = rec.get('direction')
        setup.bias = rec.get('bias')
        setup.confidence = float(rec.get('confidence', 0))
        setup.allocation_pct = float(rec.get('allocation_pct', 0))
        setup.leverage = float(rec.get('leverage', 0))
        setup.stop_price = rec.get('stop_price')
        setup.take_profit_price = rec.get('take_profit_price')
        setup.tp1 = rec.get('tp1')
        setup.tp2 = rec.get('tp2')
        setup.trail = rec.get('trail')
        setup.ema_retouch_level = rec.get('ema_retouch_level')
        setup.tp_source = rec.get('tp_source')
        setup.sl_source = rec.get('sl_source')
        setup.rationale = json.dumps(rec.get('rationale', []))
        setup.timeframe = rec.get('timeframe_used')
        setup.ts = datetime.now(timezone.utc)
        setup.recommended = 1 if rec.get("selected_for_alloc") else 0
        setup.profile = rec.get('profile')

        if rec.get('state') == 'ACTIVE':
            setup.state = 'ACTIVE'
        elif rec.get('bias') == 'NEUTRAL':
            setup.state = 'NEUTRAL'
        elif rec.get('direction') == 'Hold':
            setup.state = 'WATCH'
        elif (rec.get('bias') == 'LONG' and rec.get('direction') == 'Buy') or (rec.get('bias') == 'SHORT' and rec.get('direction') == 'Sell'):
            setup.state = 'READY'
        else:
            setup.state = 'NEUTRAL'

        setup.levels_mode = 'ACTIONABLE' if setup.state in {'READY','ACTIVE'} and rec.get('allocation_pct', 0) > 0 else 'THEORETICAL'

        if setup.state in {'WATCH', 'READY'}:
            print(pair, rec.get('timeframe_used'), rec.get('bias'), rec.get('price'), rec.get('fib_support'), rec.get('fib_resist'), rec.get('atr'), rec.get('take_profit_price'), rec.get('tp_source'))
        print(pair, rec.get('bias'), rec.get('direction'), setup.state, rec.get('take_profit_price'), rec.get('stop_price'), setup.levels_mode)
        rec_for_alert = dict(rec)
        rec_for_alert.update({
            "pair": pair,
            "timeframe": rec.get("timeframe_used"),
            "state": setup.state,
            "price": rec.get("price"),
        })
        alert_check_and_send(pair, rec.get("timeframe_used"), rec_for_alert)

    session.commit()
    session.close()

    print(f"[scan] {datetime.now(timezone.utc).isoformat()} updated={len(recs_by_symbol)} "
          f"btc_usdc={_fetch_ticker_price('BTCUSDC')}")
def start_scanner():
    def _loop():
        while True:
            try:
                print(f"[scan] start {datetime.now(timezone.utc).isoformat()}")
                run_scan_once()
            except Exception as e:
                print("scan error:", e)
            time.sleep(REFRESH_SECONDS)
    threading.Thread(target=_loop, daemon=True).start()


@app.route('/regen')
def regen():
    threading.Thread(target=run_scan_once, daemon=True).start()
    return "Regenerating"

@app.route('/scan')
def scan_now():
    threading.Thread(target=run_scan_once, daemon=True).start()
    return "Scan triggered"

@app.route('/output')
def output():
    # Deduplicate by canonical pair (one row per pair)
    by_pair = {}
    entries = Session().query(Signals).all()
    for entry in entries:
        pair = normalize_pair(entry.pair)
        symbol = pair.replace("/", "")
        if symbol not in watch_symbols:
            continue
        # Skip empty rows
        if not entry.price and not entry.bias and not entry.direction:
            continue
        existing = by_pair.get(pair)
        # Prefer newest timestamp, then higher confidence, then non-NEUTRAL
        def score(e):
            ts = e.ts.timestamp() if e.ts else 0
            conf = e.confidence or 0
            bias = 1 if (e.bias and e.bias != "NEUTRAL") else 0
            return (ts, conf, bias)
        if existing is None or score(entry) > score(existing):
            by_pair[pair] = entry

    result = []
    for pair, entry in sorted(by_pair.items()):
        rationale = []
        if entry.rationale:
            try:
                rationale = json.loads(entry.rationale)
            except Exception:
                rationale = []
        result.append({
            "pair": pair,
            "price": entry.price,
            "signal": entry.signal,
            "direction": entry.direction,
            "bias": entry.bias,
            "confidence": entry.confidence,
            "allocation_pct": entry.allocation_pct,
            "leverage": entry.leverage,
            "selected_for_alloc": entry.recommended,
            "stop_price": entry.stop_price,
            "take_profit_price": entry.take_profit_price,
            "tp1": entry.tp1,
            "tp2": entry.tp2,
            "trail": entry.trail,
            "ema_retouch_level": entry.ema_retouch_level,
            "rationale": rationale,
            "timeframe": entry.timeframe,
            "timestamp": entry.ts,
            "updated_at": entry.ts.isoformat() if entry.ts else None,
            "recommended": entry.recommended,
            "state": entry.state,
            "levels_mode": entry.levels_mode,
            "tp_source": entry.tp_source,
            "sl_source": entry.sl_source,
            "profile": entry.profile,
        })
    # Optional: BTC dominance (market cap %) via CoinGecko
    try:
        dom = requests.get("https://api.coingecko.com/api/v3/global", timeout=10).json()
        btc_dom = dom.get("data", {}).get("market_cap_percentage", {}).get("btc")
        if btc_dom is not None:
            result.append({
                "pair": "BTC Dominance",
                "price": f"{btc_dom:.2f}%",
                "signal": None,
                "direction": "Dominance",
                "bias": "NEUTRAL",
                "confidence": None,
                "allocation_pct": None,
                "leverage": None,
                "stop_price": None,
                "take_profit_price": None,
                "ema_retouch_level": None,
                "rationale": [],
                "timeframe": None,
                "timestamp": None,
                "recommended": 0,
            })
    except Exception:
        pass
    keys = [r["pair"] for r in result]
    assert len(keys) == len(set(keys))
    return jsonify(result)


@app.route('/ohlcv')
def ohlcv():
    pair = request.args.get("pair")
    tf = request.args.get("tf", "1h")
    limit = int(request.args.get("limit", 500))
    history = request.args.get("history") == "1"
    if not pair:
        return jsonify([])
    symbol = pair.replace("/", "")
    if symbol not in available:
        return jsonify([])
    try:
        if history:
            klines = _fetch_klines_history(symbol, tf, max_candles=max(limit, 1000))
        else:
            klines = _fetch_klines(symbol, tf, limit)
    except Exception:
        return jsonify([])
    if not klines:
        return jsonify([])
    df = _klines_to_df(klines)
    df = df.sort_values("close_time")
    data = []
    for _, row in df.iterrows():
        data.append({
            "time": int(row["close_time"].timestamp()),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        })
    return jsonify(data)


@app.route('/ticker')
def ticker():
    # batch fetch 24h stats from Binance
    symbol_list = list(symbols)
    if not symbol_list:
        return jsonify([])
    try:
        resp = requests.get(
            "https://api.binance.com/api/v3/ticker/24hr",
            params={"symbols": json.dumps(symbol_list)},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        data = []
    result = []
    for item in data:
        sym = item.get("symbol")
        pair = normalize_pair(pair_labels.get(sym, sym))
        result.append({
            "pair": pair,
            "price": float(item.get("lastPrice", 0) or 0),
            "change_pct": float(item.get("priceChangePercent", 0) or 0),
            "volume": float(item.get("volume", 0) or 0),
        })
    return jsonify(result)


@app.route('/market')
def market():
    pairs = request.args.get("pairs")
    if not pairs:
        return jsonify([])
    pair_list = [p.strip() for p in pairs.split(",") if p.strip()]
    now = time.time()
    # cache by pair list key
    cache_key = ",".join(sorted(pair_list))
    if _market_cache.get("key") == cache_key and (now - _market_cache.get("ts", 0) < MARKET_CACHE_TTL):
        return jsonify(_market_cache.get("data", []))
    base_symbols = []
    for p in pair_list:
        if "/" in p:
            base_symbols.append(p.split("/")[0].upper())
    # Map base symbols to CoinGecko ids
    cg_ids = {
        "BTC": "bitcoin",
        "ETH": "ethereum",
        "ADA": "cardano",
        "SOL": "solana",
        "XRP": "ripple",
        "LTC": "litecoin",
        "SUI": "sui",
    }
    ids = [cg_ids.get(b) for b in base_symbols if cg_ids.get(b)]
    if not ids:
        return jsonify([])
    try:
        resp = requests.get(
            "https://api.coingecko.com/api/v3/coins/markets",
            params={
                "vs_currency": "usd",
                "ids": ",".join(sorted(set(ids))),
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        data = []
    by_symbol = {}
    for item in data:
        sym = (item.get("symbol") or "").upper()
        by_symbol[sym] = {
            "rank": item.get("market_cap_rank"),
            "market_cap": item.get("market_cap"),
            "price_change_24h": item.get("price_change_percentage_24h"),
            "volume_24h": item.get("total_volume"),
            "image": item.get("image"),
        }
    result = []
    for p in pair_list:
        base = p.split("/")[0].upper() if "/" in p else p
        result.append({"pair": p, **by_symbol.get(base, {})})
    _market_cache["ts"] = now
    _market_cache["key"] = cache_key
    _market_cache["data"] = result
    return jsonify(result)


@app.route('/paper_positions')
def paper_positions():
    session = Session()
    rows = session.query(PaperPosition).order_by(PaperPosition.updated_at.desc()).all()
    result = []
    for r in rows:
        result.append({
            "pair": r.pair,
            "timeframe": r.timeframe,
            "side": r.side,
            "direction": r.direction,
            "entry_time": r.entry_time.isoformat() if r.entry_time else None,
            "entry_price": r.entry_price,
            "confidence": r.confidence,
            "allocation_pct": r.allocation_pct,
            "leverage": r.leverage,
            "tp_price": r.tp_price,
            "sl_price": r.sl_price,
            "trail_price": r.trail_price,
            "tp_source": r.tp_source,
            "sl_source": r.sl_source,
            "rationale_text": r.rationale_text,
            "debug_json": r.debug_json,
            "notional": r.notional,
            "effective_notional": r.effective_notional,
            "last_price": r.last_price,
            "unrealized_pnl": r.unrealized_pnl,
            "unrealized_roi_pct": r.unrealized_roi_pct,
            "last_state": r.last_state,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        })
    session.close()
    return jsonify(result)


@app.route('/paper_trades')
def paper_trades():
    limit = int(request.args.get("limit", 100))
    pair_filter = request.args.get("pair")
    tf_filter = request.args.get("timeframe")
    session = Session()
    q = session.query(PaperTrade)
    if pair_filter:
        q = q.filter(PaperTrade.pair == pair_filter)
    if tf_filter:
        q = q.filter(PaperTrade.timeframe == tf_filter)
    rows = q.order_by(PaperTrade.exit_time.desc()).limit(limit).all()
    result = []
    for r in rows:
        result.append({
            "pair": r.pair,
            "timeframe": r.timeframe,
            "side": r.side,
            "direction": r.direction,
            "entry_time": r.entry_time.isoformat() if r.entry_time else None,
            "entry_price": r.entry_price,
            "exit_time": r.exit_time.isoformat() if r.exit_time else None,
            "exit_price": r.exit_price,
            "exit_reason": r.exit_reason,
            "confidence": r.confidence,
            "allocation_pct": r.allocation_pct,
            "leverage": r.leverage,
            "tp_price": r.tp_price,
            "sl_price": r.sl_price,
            "trail_price_final": r.trail_price_final,
            "tp_source": r.tp_source,
            "sl_source": r.sl_source,
            "gross_return_pct": r.gross_return_pct,
            "net_return_pct": r.net_return_pct,
            "pnl_amount": r.pnl_amount,
            "equity_before": r.equity_before,
            "equity_after": r.equity_after,
            "rationale_text": r.rationale_text,
            "debug_json": r.debug_json,
        })
    session.close()
    return jsonify(result)


@app.route('/paper_trades.csv')
def paper_trades_csv():
    pair_filter = request.args.get("pair")
    tf_filter = request.args.get("timeframe")
    session = Session()
    q = session.query(PaperTrade)
    if pair_filter:
        q = q.filter(PaperTrade.pair == pair_filter)
    if tf_filter:
        q = q.filter(PaperTrade.timeframe == tf_filter)
    rows = q.order_by(PaperTrade.exit_time.desc()).all()
    header = [
        "pair","timeframe","side","direction","entry_time","entry_price","exit_time","exit_price",
        "exit_reason","confidence","allocation_pct","leverage","tp_price","sl_price","trail_price_final",
        "tp_source","sl_source","gross_return_pct","net_return_pct","pnl_amount","equity_before","equity_after",
        "rationale_text","debug_json"
    ]
    lines = [",".join(header)]
    for r in rows:
        row = [
            r.pair, r.timeframe, r.side, r.direction,
            r.entry_time.isoformat() if r.entry_time else "",
            r.entry_price, r.exit_time.isoformat() if r.exit_time else "", r.exit_price,
            r.exit_reason, r.confidence, r.allocation_pct, r.leverage,
            r.tp_price, r.sl_price, r.trail_price_final,
            r.tp_source, r.sl_source,
            r.gross_return_pct, r.net_return_pct, r.pnl_amount,
            r.equity_before, r.equity_after,
            (r.rationale_text or "").replace(",", " "),
            (r.debug_json or "").replace(",", " "),
        ]
        lines.append(",".join([str(x) if x is not None else "" for x in row]))
    session.close()
    return "\\n".join(lines), 200, {"Content-Type": "text/csv"}


@app.route('/paper_stats')
def paper_stats():
    session = Session()
    trades = session.query(PaperTrade).order_by(PaperTrade.exit_time.asc()).all()
    portfolio = session.query(PaperPortfolio).first()
    start_equity = portfolio.equity if portfolio else 1000.0
    if trades:
        start_equity = trades[0].equity_before if trades[0].equity_before is not None else start_equity
    equity = start_equity
    peak = equity
    max_dd = 0.0
    wins = 0
    losses = 0
    for t in trades:
        if t.equity_after is not None:
            equity = t.equity_after
        peak = max(peak, equity)
        if peak > 0:
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
        if t.net_return_pct is not None:
            if t.net_return_pct >= 0:
                wins += 1
            else:
                losses += 1
    total_trades = wins + losses
    win_rate = (wins / total_trades) * 100.0 if total_trades else 0.0
    roi_pct = ((equity - start_equity) / start_equity) * 100.0 if start_equity else 0.0
    session.close()
    return jsonify({
        "equity": equity,
        "start_equity": start_equity,
        "roi_pct": roi_pct,
        "max_drawdown_pct": max_dd * 100.0,
        "total_trades": total_trades,
        "win_rate": win_rate,
    })


@app.route('/paper_equity')
def paper_equity():
    session = Session()
    trades = session.query(PaperTrade).order_by(PaperTrade.exit_time.asc()).all()
    points = []
    for t in trades:
        if t.exit_time is None:
            continue
        points.append({
            "time": t.exit_time.isoformat(),
            "equity": t.equity_after,
        })
    session.close()
    return jsonify(points)


@app.route('/api/paper_equity')
def api_paper_equity():
    range_param = request.args.get("range")
    start_param = request.args.get("start")
    end_param = request.args.get("end")
    resolution = request.args.get("resolution", "1d")
    initial_equity = float(request.args.get("initial_equity", PAPER_START_EQUITY))

    now = datetime.now(timezone.utc)
    if end_param:
        end_dt = datetime.fromisoformat(end_param.replace("Z", "+00:00"))
    else:
        end_dt = now

    start_dt = None
    if start_param:
        start_dt = datetime.fromisoformat(start_param.replace("Z", "+00:00"))
    elif range_param:
        delta = _parse_range_param(range_param)
        if delta == "all":
            start_dt = end_dt - timedelta(days=365 * 5)
        elif isinstance(delta, timedelta):
            start_dt = end_dt - delta
    if start_dt is None:
        start_dt = end_dt - timedelta(days=30)

    cache_key = f"{start_dt.isoformat()}|{end_dt.isoformat()}|{resolution}|{initial_equity}"
    cached = _equity_cache.get(cache_key)
    if cached and (time.time() - cached["ts"] < EQUITY_CACHE_TTL):
        return jsonify(cached["data"])

    session = Session()
    points, summary, events = build_equity_series(session, start_dt, end_dt, resolution, initial_equity)
    session.close()
    payload = {
        "start": start_dt.isoformat(),
        "end": end_dt.isoformat(),
        "resolution": resolution,
        "initial_equity": initial_equity,
        "points": points,
        "points_count": len(points),
        "summary": summary,
        "events": events,
    }
    _equity_cache[cache_key] = {"ts": time.time(), "data": payload}
    return jsonify(payload)


@app.route('/api/paper_equity.csv')
def api_paper_equity_csv():
    data = api_paper_equity().get_json()
    header = ["time", "equity", "unrealized", "cum_pnl", "trades"]
    lines = [",".join(header)]
    for p in data.get("points", []):
        lines.append(",".join([str(p.get(k, "")) for k in header]))
    return "\n".join(lines), 200, {"Content-Type": "text/csv"}


@app.route('/paper_reset')
def paper_reset():
    session = Session()
    paper_sim.reset_paper(session)
    session.close()
    return "Paper trading reset"

@app.route('/alert_test')
def alert_test():
    from alerts import send_alert
    send_alert("TEST ALERT", "This is a test notification.")
    return "Alert sent"

@app.route('/paper/test_open', methods=['POST'])
def paper_test_open():
    pair = request.args.get("pair", "BTC/USDC")
    tf = request.args.get("tf", "1d")
    symbol = pair.replace("/", "")
    if symbol not in available:
        return "Unknown pair", 400
    price = _fetch_ticker_price(symbol)
    if price is None:
        return "No price", 400
    signal = {
        "pair": pair,
        "timeframe_used": tf,
        "state": "READY",
        "direction": "Buy",
        "bias": "LONG",
        "confidence": 0.9,
        "allocation_pct": 10.0,
        "leverage": 3.0,
        "take_profit_price": price * 1.01,
        "stop_price": price * 0.99,
        "tp_source": "TEST",
        "sl_source": "TEST",
        "selected_for_alloc": True,
    }
    session = Session()
    # clear any existing position for this pair/tf to make test deterministic
    session.query(PaperPosition).filter_by(pair=pair, timeframe=tf).delete()
    session.commit()
    remaining = session.query(PaperPosition).filter_by(pair=pair, timeframe=tf).count()
    res = paper_sim.update_position(session, pair, tf, signal, price, datetime.now(timezone.utc))
    session.commit()
    session.close()
    if not res:
        return jsonify({"event": "NONE"})
    # avoid serializing ORM objects
    payload = {"event": res.get("event"), "remaining_before": remaining}
    if res.get("reason"):
        payload["reason"] = res.get("reason")
    return jsonify(payload)

@app.route('/pair/<path:pair>')
def pair_view(pair):
    symbol = pair.replace("/", "")
    if symbol not in watch_symbols:
        return f"Unknown pair: {pair}", 404
    entry = Session().query(Signals).filter_by(pair=pair).order_by(Signals.ts.desc()).first()
    if entry is None:
        return f"No data yet for {pair}. Try /regen.", 404
    bias = entry.bias or "NEUTRAL"

    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>__PAIR__ · Crypto Scanner</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    :root { --bg:#071021; --surface:#0f222b; --surface-2:#0b1720; --border:rgba(255,255,255,0.06); --text:#E6EEF3; --muted:#98A2AA; --pos:#28C090; --neg:#FF6B6B; --accent:#5BC0EB; --radius:14px; }
    * { box-sizing: border-box; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--text); }
    header { height:56px; display:flex; align-items:center; justify-content:space-between; padding:0 24px; border-bottom:1px solid var(--border); background:#081521; }
    a { color:var(--text); text-decoration:none; }
    .layout { padding:24px 56px; display:grid; gap:24px; }
    .topbar { display:flex; align-items:center; justify-content:space-between; gap:16px; }
    .title { font-size:22px; font-weight:700; }
    .muted { color:var(--muted); font-size:12px; }
    .mode-toggle { display:flex; gap:4px; background:var(--surface); border:1px solid var(--border); border-radius:999px; padding:4px; }
    .mode-toggle button { border:none; background:transparent; color:var(--muted); font-size:12px; padding:6px 12px; border-radius:999px; cursor:pointer; }
    .mode-toggle button.active { background:#0d2a34; color:var(--text); }
    .tabs { display:flex; gap:6px; flex-wrap:wrap; }
    .tabs button { background:var(--surface-2); color:var(--muted); border:1px solid var(--border); border-radius:999px; padding:6px 10px; font-size:12px; cursor:pointer; }
    .tabs button.active { color:var(--text); border-color:rgba(255,255,255,0.16); }
    .chart-wrap { background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:16px; }
    #chartMain { height:360px; }
    #chartRsi { height:140px; margin-top:8px; display:none; }
    #chartStoch { height:140px; margin-top:8px; display:none; }
    .summary { display:grid; gap:8px; background:var(--surface-2); border:1px solid var(--border); border-radius:var(--radius); padding:12px; }
    .grid { display:grid; grid-template-columns: 2fr 1fr; gap:16px; }
    @media (max-width:900px){ .grid { grid-template-columns:1fr; } .layout { padding:16px; } }
  </style>
</head>
<body>
  <header>
    <a href="/">← Back</a>
    <div class="mode-toggle">
      <button id="modeBasic" class="active">Basic</button>
      <button id="modePro">Pro</button>
    </div>
  </header>
  <div class="layout">
    <div class="topbar">
      <div>
        <div class="title">__PAIR__</div>
        <div class="muted" id="price">Price: —</div>
      </div>
      <div class="tabs" id="ranges">
        <button data-range="today" class="active">Today</button>
        <button data-range="24h">24h</button>
        <button data-range="7d">7d</button>
        <button data-range="30d">30d</button>
        <button data-range="90d">90d</button>
        <button data-range="1y">1y</button>
        <button data-range="all">All</button>
      </div>
    </div>

    <div class="grid">
      <div class="chart-wrap">
        <div id="chartMain"></div>
        <div id="chartRsi"></div>
        <div id="chartStoch"></div>
      </div>
      <div class="summary">
        <div class="muted">Summary</div>
        <div>Volume 24h: <span id="vol24">—</span></div>
        <div>Volume Δ 24h: <span id="volChange">—</span></div>
        <div>Bias: <span id="bias">__BIAS__</span></div>
        <div>Direction: <span id="dir">__DIR__</span></div>
        <div>Rank: <span id="rank">—</span></div>
        <div>Market Cap: <span id="mcap">—</span></div>
        <div>Sentiment: <span id="sentiment">—</span></div>
      </div>
    </div>
  </div>

  <script>
    const pair = "__PAIR__";
    const priceEl = document.getElementById('price');
    const vol24El = document.getElementById('vol24');
    const volChangeEl = document.getElementById('volChange');
    const rankEl = document.getElementById('rank');
    const mcapEl = document.getElementById('mcap');
    const modeBasic = document.getElementById('modeBasic');
    const modePro = document.getElementById('modePro');
    const ranges = document.querySelectorAll('#ranges button');
    const chartMainEl = document.getElementById('chartMain');
    const chartRsiEl = document.getElementById('chartRsi');
    const chartStochEl = document.getElementById('chartStoch');

    let uiMode = localStorage.getItem('ui_mode') || 'basic';
    if (uiMode === 'pro') { modePro.classList.add('active'); modeBasic.classList.remove('active'); chartRsiEl.style.display='block'; chartStochEl.style.display='block'; }

    modeBasic.onclick = () => { uiMode = 'basic'; localStorage.setItem('ui_mode', uiMode); modeBasic.classList.add('active'); modePro.classList.remove('active'); chartRsiEl.style.display='none'; chartStochEl.style.display='none'; loadRange(currentRange); };
    modePro.onclick = () => { uiMode = 'pro'; localStorage.setItem('ui_mode', uiMode); modePro.classList.add('active'); modeBasic.classList.remove('active'); chartRsiEl.style.display='block'; chartStochEl.style.display='block'; loadRange(currentRange); };

    const rangeMap = { today:{tf:'1h',limit:12}, '24h':{tf:'1h',limit:24}, '7d':{tf:'1h',limit:168}, '30d':{tf:'4h',limit:180}, '90d':{tf:'4h',limit:540}, '1y':{tf:'1d',limit:365}, all:{tf:'1d',limit:10000,history:1} };
    let currentRange = 'today';

    let chart, lineSeries, candleSeries, rsiChart, rsiSeries, stochChart, stochK, stochD;
    function initCharts() {
      if (!chart) {
        chart = LightweightCharts.createChart(chartMainEl, { layout:{ background:{ color:'#0f222b' }, textColor:'#E6EEF3' }, grid:{ vertLines:{ color:'rgba(255,255,255,0.05)' }, horzLines:{ color:'rgba(255,255,255,0.05)' } }, rightPriceScale:{ borderColor:'rgba(255,255,255,0.08)' }, timeScale:{ borderColor:'rgba(255,255,255,0.08)' } });
        lineSeries = chart.addLineSeries({ color:'#28C090', lineWidth:2, priceLineVisible:false, lastValueVisible:false });
        candleSeries = chart.addCandlestickSeries({ upColor:'#28C090', downColor:'#FF6B6B', borderUpColor:'#28C090', borderDownColor:'#FF6B6B', wickUpColor:'#28C090', wickDownColor:'#FF6B6B', priceLineVisible:false, lastValueVisible:false });
        new ResizeObserver(()=>{ chart.applyOptions({ width: chartMainEl.clientWidth, height: chartMainEl.clientHeight }); }).observe(chartMainEl);
      }
      if (!rsiChart) {
        rsiChart = LightweightCharts.createChart(chartRsiEl, { layout:{ background:{ color:'#0f222b' }, textColor:'#E6EEF3' }, rightPriceScale:{ borderColor:'rgba(255,255,255,0.08)' }, timeScale:{ borderColor:'rgba(255,255,255,0.08)' } });
        rsiSeries = rsiChart.addLineSeries({ color:'#28C090', lineWidth:2 });
        new ResizeObserver(()=>{ rsiChart.applyOptions({ width: chartRsiEl.clientWidth, height: chartRsiEl.clientHeight }); }).observe(chartRsiEl);
      }
      if (!stochChart) {
        stochChart = LightweightCharts.createChart(chartStochEl, { layout:{ background:{ color:'#0f222b' }, textColor:'#E6EEF3' }, rightPriceScale:{ borderColor:'rgba(255,255,255,0.08)' }, timeScale:{ borderColor:'rgba(255,255,255,0.08)' } });
        stochK = stochChart.addLineSeries({ color:'#FFB454', lineWidth:2 });
        stochD = stochChart.addLineSeries({ color:'#5BC0EB', lineWidth:2 });
        new ResizeObserver(()=>{ stochChart.applyOptions({ width: chartStochEl.clientWidth, height: chartStochEl.clientHeight }); }).observe(chartStochEl);
      }
    }

    function computeRSI(values, period=14) { let gains=0, losses=0; const rsi=Array(values.length).fill(null); for (let i=1;i<values.length;i++){ const ch=values[i]-values[i-1]; if (i<=period){ if(ch>=0) gains+=ch; else losses-=ch; if(i===period){ const rs=losses===0?100:gains/losses; rsi[i]=100-(100/(1+rs)); } } else { gains=(gains*(period-1)+Math.max(ch,0))/period; losses=(losses*(period-1)+Math.max(-ch,0))/period; const rs=losses===0?100:gains/losses; rsi[i]=100-(100/(1+rs)); } } return rsi; }
    function computeStochRSI(rsi, period=14, k=3, d=3){ const st=Array(rsi.length).fill(null); for(let i=period;i<rsi.length;i++){ const win=rsi.slice(i-period,i+1).filter(v=>v!=null); if(!win.length) continue; const min=Math.min(...win), max=Math.max(...win); const den=max-min; st[i]=den===0?0.5:(rsi[i]-min)/den; } const kArr=Array(st.length).fill(null); for(let i=0;i<st.length;i++){ const win=st.slice(Math.max(0,i-k+1),i+1).filter(v=>v!=null); if(!win.length) continue; kArr[i]=win.reduce((a,b)=>a+b,0)/win.length; } const dArr=Array(kArr.length).fill(null); for(let i=0;i<kArr.length;i++){ const win=kArr.slice(Math.max(0,i-d+1),i+1).filter(v=>v!=null); if(!win.length) continue; dArr[i]=win.reduce((a,b)=>a+b,0)/win.length; } return {k:kArr, d:dArr}; }

    async function fetchOHLC(tf, limit, history=0){ const res = await fetch(`/ohlcv?pair=${encodeURIComponent(pair)}&tf=${tf}&limit=${limit}${history?`&history=1`:''}`); return res.json(); }

    async function loadRange(rangeKey){
      currentRange = rangeKey;
      ranges.forEach(b=>b.classList.toggle('active', b.dataset.range===rangeKey));
      initCharts();
      const cfg = rangeMap[rangeKey];
      const ohlc = await fetchOHLC(cfg.tf, cfg.limit, cfg.history);
      if (!ohlc.length) return;
      priceEl.textContent = `Price: ${ohlc[ohlc.length-1].close}`;
      const vol24 = ohlc.slice(-24).reduce((a,b)=>a+(b.volume||0),0);
      const prev24 = ohlc.slice(-48,-24).reduce((a,b)=>a+(b.volume||0),0);
      vol24El.textContent = vol24.toFixed(2);
      const vchg = prev24 ? ((vol24-prev24)/prev24)*100 : 0;
      volChangeEl.textContent = `${vchg.toFixed(2)}%`;
      const line = ohlc.map(p=>({time:p.time, value:p.close}));
      const candles = ohlc.map(p=>({time:p.time, open:p.open, high:p.high, low:p.low, close:p.close}));
      if (uiMode==='basic') { candleSeries.setData([]); lineSeries.setData(line); }
      else { lineSeries.setData([]); candleSeries.setData(candles); }
      chart.timeScale().fitContent();

      if (uiMode==='pro') {
        const closes = ohlc.map(p=>p.close);
        const rsi = computeRSI(closes, 14);
        const stoch = computeStochRSI(rsi, 14, 3, 3);
        rsiSeries.setData(ohlc.map((p,i)=>({time:p.time, value:rsi[i]})));
        stochK.setData(ohlc.map((p,i)=>({time:p.time, value:stoch.k[i]})));
        stochD.setData(ohlc.map((p,i)=>({time:p.time, value:stoch.d[i]})));
        rsiChart.timeScale().fitContent();
        stochChart.timeScale().fitContent();
      }

      try {
        const mk = await fetch(`/market?pairs=${encodeURIComponent(pair)}`);
        const m = await mk.json();
        if (m && m[0]) {
          rankEl.textContent = m[0].rank ? `#${m[0].rank}` : '—';
          mcapEl.textContent = m[0].market_cap ? `$${Number(m[0].market_cap).toLocaleString()}` : '—';
        }
      } catch (e) {}
    }

    ranges.forEach(b=>b.onclick=()=>loadRange(b.dataset.range));
    loadRange('today');
  </script>
</body>
</html>
"""
    return (
        html
        .replace("__PAIR__", pair)
        .replace("__BIAS__", bias)
        .replace("__DIR__", entry.direction or "")
    )


@app.route('/')
def index():
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Crypto Scanner</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    :root { --bg:#071021; --surface:#0f222b; --surface-2:#0b1720; --border:rgba(255,255,255,0.06); --text:#E6EEF3; --muted:#98A2AA; --pos:#28C090; --neg:#FF6B6B; --accent:#5BC0EB; --radius:14px; --radius-sm:6px; --gap:16px; }
    * { box-sizing: border-box; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--text); }
    .app { min-height:100vh; display:flex; flex-direction:column; }
    header { height:56px; display:flex; align-items:center; justify-content:space-between; padding:0 24px; border-bottom:1px solid var(--border); background:#081521; }
    .title { font-size:14px; font-weight:600; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); }
    .header-actions { display:flex; align-items:center; gap:12px; }
    .pill { padding:6px 10px; border-radius:999px; font-size:12px; border:1px solid var(--border); color:var(--muted); }
    .mode-toggle { display:flex; gap:4px; background:var(--surface); border:1px solid var(--border); border-radius:999px; padding:4px; }
    .mode-toggle button { border:none; background:transparent; color:var(--muted); font-size:12px; padding:6px 12px; border-radius:999px; cursor:pointer; }
    .mode-toggle button.active { background:#0d2a34; color:var(--text); }
    .layout { padding:24px 56px; display:grid; gap:24px; }
    .grid { display:grid; gap:var(--gap); grid-template-columns:repeat(3,minmax(0,1fr)); }
    @media (max-width:1100px){ .grid{grid-template-columns:repeat(2,minmax(0,1fr));} }
    @media (max-width:720px){ .grid{grid-template-columns:1fr;} header{padding:0 16px;} .layout{padding:16px;} }
    .card { background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:16px; cursor:pointer; transition:transform 120ms ease,border-color 120ms ease,box-shadow 120ms ease; display:grid; gap:8px; aspect-ratio:3/2; }
    .card:hover,.card:focus{ transform:translateY(-2px); border-color:rgba(255,255,255,0.12); box-shadow:0 12px 28px rgba(0,0,0,0.25); outline:none; }
    .card-header{ display:flex; justify-content:space-between; align-items:center; }
    .pair{ font-weight:600; letter-spacing:0.02em; }
    .price{ font-size:20px; font-weight:700; }
    .muted{ color:var(--muted); font-size:12px; }
    .change.pos{ color:var(--pos); }
    .change.neg{ color:var(--neg); }
    .spark{ height:40px; }
    .signals{ background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:16px; }
    table{ width:100%; border-collapse:collapse; font-size:12px; }
    th,td{ text-align:left; padding:10px 6px; border-bottom:1px solid var(--border); }
    th{ color:var(--muted); font-weight:500; text-transform:uppercase; letter-spacing:0.08em; }
    .badge{ padding:4px 8px; border-radius:999px; font-size:11px; }
    .buy{ background:rgba(40,192,144,0.15); color:var(--pos); }
    .sell{ background:rgba(255,107,107,0.15); color:var(--neg); }
    .hold{ background:rgba(91,192,235,0.15); color:var(--accent); }
    .meta-badges { display:flex; gap:6px; flex-wrap:wrap; }
    .badge-soft { background: rgba(255,255,255,0.06); color: var(--muted); }
    .badge-pos { background: rgba(40,192,144,0.15); color: var(--pos); }
    .badge-neg { background: rgba(255,107,107,0.15); color: var(--neg); }
    .pair-icon { width:18px; height:18px; border-radius:50%; object-fit:cover; margin-right:6px; vertical-align:middle; }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="title">Crypto Scanner</div>
      <div class="header-actions">
        <div class="mode-toggle">
          <button id="modeBasic" class="active">Basic</button>
          <button id="modePro">Pro</button>
        </div>
        <div class="pill" id="status">offline</div>
      </div>
    </header>
    <div class="layout">
      <section>
        <div class="grid" id="pairGrid"></div>
      </section>
      <section class="signals">
        <h3>Signals</h3>
        <table>
          <thead>
            <tr>
              <th>Pair</th><th>Price</th><th>Direction</th><th>Bias</th><th>Confidence</th><th>Allocation</th><th>Leverage</th><th>TP</th><th>SL</th><th>TF</th><th>State</th>
            </tr>
          </thead>
          <tbody id="signalsBody"></tbody>
        </table>
      </section>

      <section class="signals">
        <h3>Paper Portfolio</h3>
        <div class="muted" id="paperStats">—</div>
        <div id="equityChart" style="height:220px;margin-top:12px;"></div>
      </section>

      <section class="signals">
        <h3>Open Paper Positions</h3>
        <table>
          <thead>
            <tr>
              <th>Pair</th><th>TF</th><th>Side</th><th>Entry</th><th>TP</th><th>SL</th><th>Alloc %</th><th>Lev</th>
            </tr>
          </thead>
          <tbody id="paperPos"></tbody>
        </table>
      </section>

      <section class="signals">
        <h3>Paper Trades</h3>
        <table>
          <thead>
            <tr>
              <th>Pair</th><th>TF</th><th>Side</th><th>Entry</th><th>Exit</th><th>Reason</th><th>ROI%</th>
            </tr>
          </thead>
          <tbody id="paperTrades"></tbody>
        </table>
      </section>
    </div>
  </div>

  <script>
    const grid = document.getElementById('pairGrid');
    const signalsBody = document.getElementById('signalsBody');
    const statusEl = document.getElementById('status');
    const modeBasic = document.getElementById('modeBasic');
    const modePro = document.getElementById('modePro');

    let uiMode = localStorage.getItem('ui_mode') || 'basic';
    if (uiMode === 'pro') { modePro.classList.add('active'); modeBasic.classList.remove('active'); }
    modeBasic.onclick = () => { uiMode = 'basic'; localStorage.setItem('ui_mode', uiMode); modeBasic.classList.add('active'); modePro.classList.remove('active'); };
    modePro.onclick = () => { uiMode = 'pro'; localStorage.setItem('ui_mode', uiMode); modePro.classList.add('active'); modeBasic.classList.remove('active'); };

    const icons = {
      BTC: `<svg viewBox="0 0 64 64" width="18" height="18" fill="none"><circle cx="32" cy="32" r="30" fill="#F7931A"/><path d="M36.5 19c4.7.6 7.6 4.7 6.7 8.8-.7 3.3-3.1 5-5.7 5.7 3.3 1.2 5.4 3.7 4.7 7.5-.8 4.7-4.9 7.2-10.6 7.3h-8.2V17.3h8.7c1.7 0 3.2.1 4.4.4Zm-8 10.4h4.3c2.7 0 4.8-.8 5.2-3 .5-2.6-1.4-3.6-4-3.7h-5.5v6.7Zm0 14.8h5.7c3.2 0 5.6-1.1 6.1-3.9.6-3.2-2.3-4.3-5.5-4.3h-6.3v8.2Z" fill="#fff"/></svg>`,
      ETH: `<svg viewBox="0 0 64 64" width="18" height="18"><circle cx="32" cy="32" r="30" fill="#627EEA"/><path d="M32 10 20 32l12 7 12-7-12-22Zm0 44 12-17-12 7-12-7 12 17Z" fill="#fff"/></svg>`,
      ADA: `<svg viewBox="0 0 64 64" width="18" height="18"><circle cx="32" cy="32" r="30" fill="#0033AD"/><circle cx="32" cy="32" r="4" fill="#fff"/><g fill="#fff"><circle cx="20" cy="32" r="2.5"/><circle cx="44" cy="32" r="2.5"/><circle cx="26" cy="22" r="2.5"/><circle cx="38" cy="22" r="2.5"/><circle cx="26" cy="42" r="2.5"/><circle cx="38" cy="42" r="2.5"/></g></svg>`,
      SOL: `<svg viewBox="0 0 64 64" width="18" height="18"><circle cx="32" cy="32" r="30" fill="#1E1E1E"/><path d="M18 22h28l-4 6H14l4-6Zm0 14h28l-4 6H14l4-6Zm0 14h28l-4 6H14l4-6Z" fill="#00FFA3"/></svg>`,
      XRP: `<svg viewBox="0 0 64 64" width="18" height="18"><circle cx="32" cy="32" r="30" fill="#23292F"/><path d="M18 22c4 4 10 6 14 6s10-2 14-6h4c-5 6-12 10-18 10s-13-4-18-10h4Zm28 20c-4-4-10-6-14-6s-10 2-14 6h-4c5-6 12-10 18-10s13 4 18 10h-4Z" fill="#fff"/></svg>`,
      LTC: `<svg viewBox="0 0 64 64" width="18" height="18"><circle cx="32" cy="32" r="30" fill="#345D9D"/><path d="M26 44h18l2-6h-12l4-16h-6l-2 8-4 2-1 4 3-1-2 9Z" fill="#fff"/></svg>`,
      SUI: `<svg viewBox="0 0 64 64" width="18" height="18"><circle cx="32" cy="32" r="30" fill="#4CA3FF"/><path d="M32 12c6 8 14 16 14 26 0 8-6 14-14 14s-14-6-14-14c0-10 8-18 14-26Zm0 10c-4 6-8 11-8 16 0 4 3 8 8 8s8-4 8-8c0-5-4-10-8-16Z" fill="#fff"/></svg>`,
    };
    const pairMeta = {"BTC/USDC":{name:"Bitcoin",symbol:"BTC"},"ETH/USDC":{name:"Ethereum",symbol:"ETH"},"ADA/USDC":{name:"Cardano",symbol:"ADA"},"SOL/USDC":{name:"Solana",symbol:"SOL"},"XRP/USDC":{name:"XRP",symbol:"XRP"},"LTC/USDC":{name:"Litecoin",symbol:"LTC"},"SUI/USDC":{name:"Sui",symbol:"SUI"},"ETH/BTC":{name:"Ethereum",symbol:"ETH"},"ADA/BTC":{name:"Cardano",symbol:"ADA"},"SOL/BTC":{name:"Solana",symbol:"SOL"}};
    const cardCache = new Map();
    let gridBuilt = false;

    function animateNumber(el, from, to, suffix=''){
      const start=performance.now(); const duration=300;
      function tick(now){ const t=Math.min(1,(now-start)/duration); const val=from+(to-from)*t; el.textContent=`${val.toFixed(2)}${suffix}`; if(t<1) requestAnimationFrame(tick); }
      requestAnimationFrame(tick);
    }

    async function fetchOHLC(pair, tf, limit=48){
      const res = await fetch(`/ohlcv?pair=${encodeURIComponent(pair)}&tf=${tf}&limit=${limit}`);
      return res.json();
    }

    async function renderGrid(rows, marketMap={}){
      grid.innerHTML='';
      for(const r of rows){
        const card=document.createElement('div');
        card.className='card';
        card.tabIndex=0;
        let change=0, vol24h=0, sparkData=[]; let baseline24h=null; let ohlc=null;
        try{ ohlc=await fetchOHLC(r.pair,'1h',48); if(ohlc.length>=2){ const first=ohlc[0].close; const last=ohlc[ohlc.length-1].close; baseline24h=first; change=((last-first)/first)*100; vol24h=ohlc.slice(-24).reduce((a,b)=>a+(b.volume||0),0); sparkData=ohlc.map(p=>({time:p.time,value:p.close})); } } catch(e){}
        const changeCls=change>=0?'pos':'neg';
        const changeId=`change-${r.pair.replace(/\W/g,'')}`;
        const priceId=`price-${r.pair.replace(/\W/g,'')}`;
        const volId=`vol-${r.pair.replace(/\W/g,'')}`;
        const volChgId=`volchg-${r.pair.replace(/\W/g,'')}`;
        const meta=pairMeta[r.pair]||{name:r.pair.split('/')[0],symbol:r.pair.split('/')[0]};
        const iconSvg = icons[meta.symbol] || `<svg viewBox="0 0 24 24" width="18" height="18"><circle cx="12" cy="12" r="10" fill="#5BC0EB"/></svg>`;
        const arrow=change>=0?'↗':'↘';
        const mk = marketMap[r.pair] || {};
        const rank = mk.rank ? `#${mk.rank}` : "--";
        const prevVol24 = ohlc ? ohlc.slice(-48,-24).reduce((a,b)=>a+(b.volume||0),0) : 0;
        const volChg = prevVol24 ? ((vol24h - prevVol24) / prevVol24) * 100 : 0;
        const volArrow = volChg >= 0 ? '↗' : '↘';
        const volCls = volChg >= 0 ? 'badge-pos' : 'badge-neg';
        const icon = mk.image ? `<img class="pair-icon" src="${mk.image}" alt="${meta.symbol}"/>` : iconSvg;
        const mcap = mk.market_cap ? `$${Number(mk.market_cap).toLocaleString()}` : '--';
        card.innerHTML=`<div class="card-header"><div><div class="pair">${icon} ${meta.name}</div><div class="muted">${r.pair}</div></div><div class="muted change ${changeCls}" id="${changeId}">${arrow} ${change.toFixed(2)}%</div></div><div class="meta-badges"><span class="badge badge-soft">Rank ${rank}</span><span class="badge badge-soft">MCap ${mcap}</span><span class="badge ${volCls}">${volArrow} Vol ${volChg.toFixed(2)}%</span></div><div class="price" id="${priceId}">${r.price||'--'}</div><div class="muted" id="${volId}">Vol 24h: ${vol24h?vol24h.toFixed(2):'--'}</div><div class="spark" id="spark-${r.pair.replace(/\W/g,'')}"></div>`;
        card.onclick=()=>{ window.location.href=`/pair/${encodeURIComponent(r.pair)}`; };
        grid.appendChild(card);
        const spark=card.querySelector('.spark');
        const chart=LightweightCharts.createChart(spark,{ width: spark.clientWidth || 120, height:40, layout:{ background:{ color:'transparent' }, textColor:'#98A2AA' }, grid:{ vertLines:{ visible:false }, horzLines:{ visible:false } }, rightPriceScale:{ visible:false }, timeScale:{ visible:false }, handleScroll:false, handleScale:false });
        const series=chart.addLineSeries({ color:change>=0?'#28C090':'#FF6B6B', lineWidth:2, priceLineVisible:false, lastValueVisible:false });
        if(sparkData.length){ series.setData(sparkData); }
        requestAnimationFrame(()=>{ chart.applyOptions({ width: spark.clientWidth || 120, height: 40 }); });
        cardCache.set(r.pair,{ change, price:parseFloat(r.price||'0'), vol24h, changeCls, priceId, changeId, volId, volChgId, baseline24h });
      }
      gridBuilt = true;
    }

    function updateGridFromTicker(tickers){
      const map = new Map(tickers.map(t => [t.pair, t]));
      for(const [pair, cached] of cardCache.entries()){
        const t = map.get(pair);
        if (!t) continue;
        const newPrice = Number(t.price || 0);
        const change = Number(t.change_pct || 0);
        const changeEl = document.getElementById(cached.changeId);
        const priceEl = document.getElementById(cached.priceId);
        if (changeEl) {
          changeEl.classList.toggle('pos', change >= 0);
          changeEl.classList.toggle('neg', change < 0);
          const arrow = change >= 0 ? '↗' : '↘';
          changeEl.textContent = `${arrow} ${change.toFixed(2)}%`;
        }
        if (priceEl) animateNumber(priceEl, cached.price, newPrice, '');
        cardCache.set(pair, { ...cached, change, price: newPrice });
      }
    }

    function badge(text, cls){ return `<span class="badge ${cls}">${text}</span>`; }
    function renderSignals(rows){ signalsBody.innerHTML = rows.map(r => `<tr><td>${r.pair}</td><td>${r.price||''}</td><td>${r.direction?badge(r.direction, r.direction==='Buy'?'buy':r.direction==='Sell'?'sell':'hold'):''}</td><td>${r.bias?badge(r.bias, r.bias==='LONG'?'buy':r.bias==='SHORT'?'sell':'hold'):''}</td><td>${r.confidence!=null?r.confidence.toFixed(2):''}</td><td>${r.allocation_pct!=null?r.allocation_pct.toFixed(1):''}</td><td>${r.leverage!=null?r.leverage.toFixed(1):''}</td><td>${r.take_profit_price!=null?r.take_profit_price.toFixed(6):''}</td><td>${r.stop_price!=null?r.stop_price.toFixed(6):''}</td><td>${r.timeframe||''}</td><td>${r.state||''}</td></tr>`).join(''); }

    const paperStats = document.getElementById('paperStats');
    const paperPos = document.getElementById('paperPos');
    const paperTrades = document.getElementById('paperTrades');
    const equityChartEl = document.getElementById('equityChart');
    let equityChart, equitySeries;

    function initEquityChart(){
      if (equityChart) return;
      equityChart = LightweightCharts.createChart(equityChartEl, { layout:{ background:{ color:'#0f222b' }, textColor:'#E6EEF3' }, grid:{ vertLines:{ color:'rgba(255,255,255,0.05)' }, horzLines:{ color:'rgba(255,255,255,0.05)' } }, rightPriceScale:{ borderColor:'rgba(255,255,255,0.08)' }, timeScale:{ borderColor:'rgba(255,255,255,0.08)' } });
      equitySeries = equityChart.addLineSeries({ color:'#28C090', lineWidth:2 });
      new ResizeObserver(()=>{ equityChart.applyOptions({ width: equityChartEl.clientWidth, height: equityChartEl.clientHeight }); }).observe(equityChartEl);
    }

    async function loadPaper(){
      try{
        initEquityChart();
        const [eqRes, posRes, tradesRes] = await Promise.all([
          fetch('/api/paper_equity?range=30d&resolution=1d'),
          fetch('/paper_positions'),
          fetch('/paper_trades?limit=50')
        ]);
        const eq = await eqRes.json();
        const pos = await posRes.json();
        const trades = await tradesRes.json();
        const data = eq.points.map(p=>({ time: new Date(p.time).toISOString().slice(0,10), value: p.equity }));
        equitySeries.setData(data);
        equityChart.timeScale().fitContent();
        paperStats.textContent = `Equity: ${eq.summary.equity} | ROI: ${eq.summary.roi_pct}% | Win rate: ${eq.summary.win_rate_pct}% | Trades: ${eq.summary.trades}`;
        paperPos.innerHTML = pos.map(p=>`<tr><td>${p.pair}</td><td>${p.timeframe}</td><td>${p.side}</td><td>${p.entry_price}</td><td>${p.tp_price}</td><td>${p.sl_price}</td><td>${p.allocation_pct}</td><td>${p.leverage}</td></tr>`).join('');
        paperTrades.innerHTML = trades.map(t=>`<tr><td>${t.pair}</td><td>${t.timeframe}</td><td>${t.side}</td><td>${t.entry_price}</td><td>${t.exit_price}</td><td>${t.exit_reason}</td><td>${t.net_return_pct}</td></tr>`).join('');
      } catch(e) {}
    }

    async function load(){ try { const res=await fetch('/output'); const data=await res.json(); statusEl.textContent='online'; statusEl.style.color='#28C090'; renderSignals(data); if(!gridBuilt){ const pairs=data.map(d=>d.pair).join(','); let marketMap={}; try { const mk=await fetch(`/market?pairs=${encodeURIComponent(pairs)}`); const mkData=await mk.json(); mkData.forEach(m=>{ marketMap[m.pair]=m; }); } catch(e) {} await renderGrid(data, marketMap); } } catch(e){ statusEl.textContent='offline'; statusEl.style.color='#FF6B6B'; } }

    load();
    loadPaper();
    setInterval(load, 10000);
    setInterval(loadPaper, 60000);
    setInterval(async()=>{ try { const res=await fetch('/ticker'); const data=await res.json(); updateGridFromTicker(data); } catch(e){} }, 1000);
  </script>
</body>
</html>
"""
if __name__ == '__main__':
    start_scanner()
    app.run(debug=True, host="0.0.0.0", port=5001, use_reloader=False)
