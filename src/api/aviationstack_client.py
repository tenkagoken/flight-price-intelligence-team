"""Pull flight data from the Aviationstack API for the routes in the Kaggle dataset.

The Kaggle data covers 6 Indian cities, so we request flights between their airports:

    Delhi DEL · Mumbai BOM · Bangalore BLR · Kolkata CCU · Hyderabad HYD · Chennai MAA

That is 6 x 5 = 30 directed routes = 30 API calls (the free plan allows 100 calls/month).

Setup
    1. Get a free key at https://aviationstack.com/signup/free
    2. Copy .env.example to .env and set AVIATIONSTACK_API_KEY
    3. Run from the repo root:  python -m src.api.aviationstack_client

Output
    data/external/aviationstack/flights_raw.json   (one record per flight, untouched)

Note: the free plan only supports plain HTTP, so the key travels unencrypted.
Use a key made only for this project.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
OUT_FILE = ROOT / "data" / "external" / "aviationstack" / "flights_raw.json"

AIRPORTS = {
    "DEL": "Delhi",
    "BOM": "Mumbai",
    "BLR": "Bangalore",
    "CCU": "Kolkata",
    "HYD": "Hyderabad",
    "MAA": "Chennai",
}
LIMIT = 100          # max records per call on the free plan
DELAY_SECONDS = 1.0  # be gentle with the API


def fetch_route(session: requests.Session, base_url: str, key: str, dep: str, arr: str) -> list[dict]:
    resp = session.get(
        f"{base_url}/flights",
        params={"access_key": key, "dep_iata": dep, "arr_iata": arr, "limit": LIMIT},
        timeout=30,
    )
    body = resp.json()
    if "error" in body:
        err = body["error"]
        raise RuntimeError(f"{dep}->{arr}: {err.get('code')} {err.get('message')}")
    return body.get("data", [])


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("AVIATIONSTACK_API_KEY", "").strip()
    if not key or key == "your_key_here":
        raise SystemExit("Set AVIATIONSTACK_API_KEY in .env first (see .env.example).")
    base_url = os.getenv("AVIATIONSTACK_BASE_URL", "http://api.aviationstack.com/v1")

    pulled_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records: list[dict] = []
    with requests.Session() as session:
        for dep, arr in itertools.permutations(AIRPORTS, 2):
            try:
                rows = fetch_route(session, base_url, key, dep, arr)
            except RuntimeError as exc:
                print(f"  stopped: {exc}")
                if "usage_limit" in str(exc) or "invalid_access_key" in str(exc):
                    break
                continue
            for r in rows:
                r["_query_route"] = f"{dep}-{arr}"
                r["_pulled_at_utc"] = pulled_at
            records.extend(rows)
            print(f"{dep}->{arr}: {len(rows)} flights (total {len(records)})")
            time.sleep(DELAY_SECONDS)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(records, indent=1), encoding="utf-8")
    print(f"Saved {len(records)} flight records to {OUT_FILE}")


if __name__ == "__main__":
    main()
