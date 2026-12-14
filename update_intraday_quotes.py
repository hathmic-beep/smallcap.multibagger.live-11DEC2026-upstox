import json
import os
from datetime import datetime, timedelta, timezone
import requests

LEDGER_FILE = "upstox_paper_ledger.json"
INTRADAY_FILE = "upstox_intraday_live.json"
TRAIL_STOP_DROP = 0.25
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
IST = timezone(timedelta(hours=5, minutes=30))


def fetch_ltp_quotes(instrument_keys: list[str], access_token: str) -> dict[str, dict]:
    if not instrument_keys:
        return {}

    url = "https://api.upstox.com/v3/market-quote/ltp"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }
    quotes_map = {}

    # Batch in chunks of 50 keys to stay well within query limits
    chunk_size = 50
    for i in range(0, len(instrument_keys), chunk_size):
        batch = instrument_keys[i : i + chunk_size]
        resp = requests.get(
            url,
            params={"instrument_key": ",".join(batch)},
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        raw_data = resp.json().get("data", {})

        for resp_key, q in raw_data.items():
            inst = q.get("instrument_token") or resp_key
            ltp = float(q.get("last_price") or q.get("ltp") or 0.0)
            cp = float(q.get("cp") or q.get("close_price") or 0.0)
            if ltp > 0:
                quotes_map[inst] = {"ltp": ltp, "cp": cp}

    return quotes_map


def main() -> None:
    if not UPSTOX_ACCESS_TOKEN:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN environment variable is missing.")

    if not os.path.exists(LEDGER_FILE):
        raise FileNotFoundError(f"{LEDGER_FILE} not found in working directory.")

    with open(LEDGER_FILE, "r", encoding="utf-8") as f:
        ledger = json.load(f)

    open_book = ledger.get("open_book") or {}
    cash = float(ledger.get("cash_balance", 0.0))

    instrument_keys = [
        pos["instrument_key"]
        for pos in open_book.values()
        if isinstance(pos, dict) and pos.get("instrument_key")
    ]

    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    time_str = now_ist.strftime("%H:%M:%S")

    quotes_map = fetch_ltp_quotes(instrument_keys, UPSTOX_ACCESS_TOKEN)

    invested = 0.0
    stop_alerts = []

    for sym, pos in open_book.items():
        shares = int(pos.get("shares", 0))
        inst = pos.get("instrument_key")
        fallback_px = float(pos.get("last_px") or pos.get("buy_px") or 0.0)
        ltp = quotes_map.get(inst, {}).get("ltp", fallback_px)

        invested += shares * ltp

        hwm = max(float(pos.get("high_watermark") or ltp), ltp)
        trail_stop = round(hwm * (1.0 - TRAIL_STOP_DROP), 2)
        if ltp <= trail_stop:
            stop_alerts.append({
                "symbol": sym,
                "ltp": round(ltp, 2),
                "high_watermark": round(hwm, 2),
                "trail_stop": trail_stop,
            })

    live_nav = round(cash + invested, 2)

    existing = {"date": today_str, "nav_points": []}
    if os.path.exists(INTRADAY_FILE):
        try:
            with open(INTRADAY_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and loaded.get("date") == today_str:
                existing = loaded
        except Exception:
            pass

    nav_points = list(existing.get("nav_points") or [])
    nav_points.append({"time": time_str, "nav": live_nav})

    payload = {
        "date": today_str,
        "updated_ist": f"{today_str} {time_str} IST",
        "live_nav": live_nav,
        "cash": round(cash, 2),
        "invested": round(invested, 2),
        "quotes": quotes_map,
        "stop_alerts": stop_alerts,
        "nav_points": nav_points[-300:],
    }

    with open(INTRADAY_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[Intraday] {today_str} {time_str} IST | "
        f"Live NAV: ₹{live_nav:,.2f} | Alerts: {len(stop_alerts)}"
    )


if __name__ == "__main__":
    main()
