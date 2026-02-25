from pndinit import app
from signalscript import run_scan_once, REFRESH_SECONDS, start_scanner
import threading, time

def _scan_loop():
    while True:
        try:
            run_scan_once()
        except Exception as e:
            print("scan error:", e)
        time.sleep(REFRESH_SECONDS)

if __name__ == '__main__':
    # Prefer centralized scanner loop from signalscript
    start_scanner()
    app.run(debug=True, host="0.0.0.0", port=5001, use_reloader=False)
