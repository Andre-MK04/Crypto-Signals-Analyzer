from pndinit import Signals, symbol, signals, close

# Generate Signals
setup = Signals.find(symbol)
if setup is None:
    setup = Signals.get_or_create(symbol)
setup.price = str(close)
setup.signal = float(signals.iloc[-1:]['signal'].values)
if setup.signal ==1.0 and float(signals['RSI'].iloc[-1:].values) >= 50.0 \
    and float(signals['positions'].iloc[-1:].values) != -1.0:
    setup.direction = "Buy"
if setup.signal == 0.0 and float(signals['RSI'].iloc[-1:].values) <= 50.0 \
    and float(signals['positions'].iloc[-1:].values) == -1.0:
    setup.direction == "Sell"