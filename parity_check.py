import json
from pathlib import Path
import requests
import pandas as pd
from strategy_engine import StrategyConfig, compute_indicators, compute_bias_confidence, compute_levels_at_row, recommend_trade

CONFIG = StrategyConfig()
PAIR = "BTC/USDC"
TIMEFRAME = "1d"
CACHE = Path("data_parity_cache_BTCUSDC_1d.csv")


def fetch_klines(symbol, interval, limit):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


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


def main():
    symbol = PAIR.replace("/", "")
    if CACHE.exists():
        df = pd.read_csv(CACHE)
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
    else:
        required = max(CONFIG.fib_window_by_tf.get(TIMEFRAME, 120) + 50, CONFIG.long_ema * 5, CONFIG.rsi_window * 10)
        limit = min(1000, max(required, 200))
        klines = fetch_klines(symbol, TIMEFRAME, limit)
        df = klines_to_df(klines)
        df.to_csv(CACHE, index=False)

    df = compute_indicators(df, TIMEFRAME, CONFIG)
    df_valid = df.dropna(subset=["ema_short", "ema_long", "stoch_k", "atr"])
    row = df_valid.iloc[-1]

    bias, confidence, debug = compute_bias_confidence(row, CONFIG)
    levels = compute_levels_at_row(row, bias, CONFIG)
    rec = recommend_trade(row, CONFIG)

    print("Parity Check")
    print(f"Pair: {PAIR} TF: {TIMEFRAME}")
    print(f"bias={bias} rec_bias={rec['bias']}")
    print(f"confidence={confidence:.6f} rec_confidence={rec['confidence']:.6f}")
    print(f"stop_price={levels['stop_price']} rec_stop={rec['stop_price']}")
    print(f"tp_price_fib={levels['tp_price_fib']} rec_tp={rec['take_profit_price']}")
    print(f"ema_retouch={levels['ema_retouch_level']} rec_ema_retouch={rec['ema_retouch_level']}")
    print(f"rationale={json.dumps(rec['rationale'])}")


if __name__ == "__main__":
    main()
