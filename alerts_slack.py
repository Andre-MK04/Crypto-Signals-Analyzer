import os
import requests


def send_slack(message: str) -> bool:
    url = os.getenv("SLACK_WEBHOOK_URL")
    if not url:
        print("[ALERT] slack webhook missing (SLACK_WEBHOOK_URL).")
        print("[ALERT]", message)
        return False
    try:
        resp = requests.post(url, json={"text": message}, timeout=5)
        if resp.status_code >= 400:
            print("[ALERT] slack error:", resp.status_code, resp.text)
            print("[ALERT]", message)
            return False
        return True
    except Exception as e:
        print("[ALERT] slack error:", e)
        print("[ALERT]", message)
        return False
