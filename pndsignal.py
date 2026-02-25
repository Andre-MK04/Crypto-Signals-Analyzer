import requests
import csv
from pndinit import symbols, api2, timeFrame

def gen_signals():
    print("Generating singals...")
    while True:
        for symbol in symbols:
            data = requests.get(api2 + symbol).json()
            openTime = str(data['openTime'])
            closeTime = str(data['closeTime'])
            candle_data = requests.get("https://api.binance.com/api/v1/klines?symbol=" + data['symbol'] + "&interval=" + timeFrame + "&startTime=" + openTime + "&endTime=" + closeTime).json()
            with open("data\\" + symbol + '.csv', 'wt', newline='') as  file:
                header = ['Date', 'Open', 'High', 'Low', 'Close']
                writer = csv.writer(file, delimiter=',')
                writer.writerow(i for i in header)
                for frame in candle_data:
                    writer.writerow(frame[:5])