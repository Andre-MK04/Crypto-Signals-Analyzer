from flask import Flask
import requests
from signalsdb import Session

app = Flask(__name__)

from sqlalchemy.orm import scoped_session
db = scoped_session(Session)

symbols = []
api = "https://api.binance.com/api/v3/ticker/price"
api2 = "https://api.binance.com/api/v1/ticker/24hr?symbol="
sList = requests.get(api).json()
expected = ""

for x in range(len(sList)):
    if ("BNB" in sList[x]["symbol"]):
        if sList[x]['symbol'] in expected:
            symbols.append(sList[x]['symbol'])
        if expected == "":
            symbols.append(sList[x]['symbol'])

date_list = []
open_list = []
high_list = []
low_list = []
close_list = []
volume_list = []
short_window = 9
long_window = 26
timeFrame = "15m"
