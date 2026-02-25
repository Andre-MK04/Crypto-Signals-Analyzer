import json
import os
import time
from datetime import datetime
import requests


ALERT_CONFIG = {
    "enabled": True,
    "min_seconds_between_alerts": 1800,
    "trail_threshold_pct": 0.0025,
    "enable_tp_sl_hit_alerts": True,
    "enable_exit_recommended": True,
}
ALERT_TRANSPORT = "slack"

STATE_PATH = "alert_state.json"


def load_state():
    if not os.path.exists(STATE_PATH):
        return {}
    try:
        with open(STATE_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def should_alert(prev, now_ts, bypass=False):
    if bypass:
        return True
    last_ts = prev.get("last_alert_ts", 0)
    return (now_ts - last_ts) >= ALERT_CONFIG["min_seconds_between_alerts"]


def send_telegram(title, body):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    msg = f"{title}\n{body}"
    if not token or not chat_id:
        print("[ALERT]", msg)
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": msg}
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print("[ALERT] telegram error:", e)
        print("[ALERT]", msg)


def send_alert(title, body):
    ts = datetime.now().astimezone().isoformat(timespec="seconds")
    message = f"{title}\n{body}\nTime: {ts}"
    if ALERT_TRANSPORT == "slack":
        from alerts_slack import send_slack
        ok = send_slack(message)
        if not ok:
            send_telegram(title, f"{body}\nTime: {ts}")
    else:
        send_telegram(title, f"{body}\nTime: {ts}")


def alert_check_and_send(pair, tf, signal):
    if not ALERT_CONFIG["enabled"]:
        return
    state = load_state()
    key = f"{pair}|{tf}"
    prev = state.get(key, {})
    now_ts = time.time()

    prev_state = prev.get("last_state")
    new_state = signal.get("state")
    price = signal.get("price")
    tp = signal.get("take_profit_price")
    sl = signal.get("stop_price")
    bias = signal.get("bias")
    direction = signal.get("direction")
    conf = signal.get("confidence")
    alloc = signal.get("allocation_pct")
    lev = signal.get("leverage")
    rationale = signal.get("rationale") or []

    if prev_state != "READY" and new_state == "READY":
        if should_alert(prev, now_ts):
            send_alert(
                f"🚨 READY — {pair} ({tf}) {bias}/{direction}",
                f"Confidence: {conf:.2f}\nAllocation: {alloc:.1f}%\n"
                f"Leverage: {lev:.1f}x\nTP: {tp}\nSL: {sl}\nReasons:\n - " + "\n - ".join(rationale)
            )
            prev["last_alert_ts"] = now_ts

    if prev_state != "ACTIVE" and new_state == "ACTIVE":
        if should_alert(prev, now_ts):
            send_alert(
                f"ACTIVE: {pair} ({tf}) — {bias}",
                f"Price: {price}\nTP: {tp} | SL: {sl}"
            )
            prev["last_alert_ts"] = now_ts

    if ALERT_CONFIG["enable_tp_sl_hit_alerts"]:
        if bias == "LONG" and tp is not None and price is not None and price >= tp:
            send_alert(
                f"TP HIT (simulated): {pair} ({tf})",
                f"Bias: {bias}\nTP: {tp}\nCurrent price: {price}"
            )
        if bias == "SHORT" and tp is not None and price is not None and price <= tp:
            send_alert(
                f"TP HIT (simulated): {pair} ({tf})",
                f"Bias: {bias}\nTP: {tp}\nCurrent price: {price}"
            )
        if bias == "LONG" and sl is not None and price is not None and price <= sl:
            send_alert(
                f"SL HIT (simulated): {pair} ({tf})",
                f"Bias: {bias}\nSL: {sl}\nCurrent price: {price}"
            )
        if bias == "SHORT" and sl is not None and price is not None and price >= sl:
            send_alert(
                f"SL HIT (simulated): {pair} ({tf})",
                f"Bias: {bias}\nSL: {sl}\nCurrent price: {price}"
            )

    prev_sl = prev.get("last_sl")
    if sl is not None and prev_sl is not None and price is not None:
        delta = abs(sl - prev_sl) / price
        if delta >= ALERT_CONFIG["trail_threshold_pct"]:
            if should_alert(prev, now_ts):
                send_alert(
                    f"Trail Stop Updated: {pair} ({tf})",
                    f"Old SL: {prev_sl}\nNew SL: {sl}\nPrice: {price}"
                )
                prev["last_alert_ts"] = now_ts

    if ALERT_CONFIG["enable_exit_recommended"]:
        if prev_state == "READY" and new_state in {"WATCH", "NEUTRAL"}:
            if should_alert(prev, now_ts):
                send_alert(
                    f"EXIT RECOMMENDED: {pair} ({tf})",
                    f"Previous state: READY\nNew state: {new_state}\nPrice: {price}"
                )
                prev["last_alert_ts"] = now_ts

    prev["last_state"] = new_state
    prev["last_tp"] = tp
    prev["last_sl"] = sl
    state[key] = prev
    save_state(state)
