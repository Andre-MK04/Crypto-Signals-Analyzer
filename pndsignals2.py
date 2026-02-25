from pndinit import symbol, pd, talib, short_window, long_window, RSI_window, np

# build DataFrame
df = pd.read_cdv("data\\" + symbol + '.csv', header=0)
df['Date'] = pd.to_datetime(df['Date'], unit='ms')

# Use TA Lib to generate moving averages
signals = pd.DataFrame(index=df.index)
signals['signal'] = 0.0
signals['short_ema'] = talib.EMA(df['Close'], short_window)
signals['long_ema'] = talib.EMA(df['Close'], long_window)
signals['RSI'] = talib.RSI(df['Close'], RSI_window)
signals['signal'][short_window:] = np.where(signals['short_ema'][short_window:] > signals['long_ema'][short_window:], 1.0, 0.0)
signals['positions'] = signals['signal'].diff()
print(float(signals['positions'].iloc[-1:].values), float(signals['signal'].iloc[-1:].values), float(signals['RSI'].iloc[-1:].values), symbol)
close_value =float(df['Close'].iloc[-1:].values)
close = str('{:.8f}'.format(close_value))