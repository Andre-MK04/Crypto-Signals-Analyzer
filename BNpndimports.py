import requests, talib, threading, time, csv
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mplfinance.original_flavor import candlestick_ohlc as candles
import matplotlib.dates as mdates
from signalsdb import Session, Signals
from flask import Flask, request, url_for, jsonify
