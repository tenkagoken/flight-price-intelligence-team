"""Scrape published flight deals from I Know The Pilot (iknowthepilot.com).

How it works
1. Read the sitemap letter pages (/sitemap/A ... /sitemap/Z) to get every
   destination page (e.g. /london/cheap-flights).
2. Visit each destination page and read its deal cards
   (price, title, publish date, expired badge).
3. Save the raw rows to data/external/scraped/iktp_deals_raw.csv.

Politeness
- robots.txt is checked before every request (only /flight.ashx,
  /wp-Airline-Open.aspx and /UpdateSearch.ashx are disallowed for all agents).
- One request at a time with a delay between requests.
- An honest User-Agent that identifies this as a student project.

Run from the repo root:
    python -m src.scraping.iktp_scraper
"""

from __future__ import annotations

import csv
import string
import time
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://iknowthepilot.com"
USER_AGENT = "FlightPriceIntelligence-StudentProject/1.0 (educational, non-commercial)"
DELAY_SECONDS = 1.5
TIMEOUT = 30

ROOT = Path(__file__).resolve().parents[2]
OUT_FILE = ROOT / "data" / "external" / "scraped" / "iktp_deals_raw.csv"

FIELDS = [
    "destination_name",
    "destination_url",
    "card_price",
    "title",
    "published",
    "expired_badge",
    "scraped_at_utc",
]


class PoliteSession:
    """requests.Session wrapper that obeys robots.txt and waits between calls."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.robots = urllib.robotparser.RobotFileParser()
        robots_txt = self.session.get(urljoin(BASE_URL, "/robots.txt"), timeout=TIMEOUT).text
        self.robots.parse(robots_txt.splitlines())
        self._last_call = 0.0

    def get_html(self, url: str) -> str | None:
        if not self.robots.can_fetch(USER_AGENT, url):
            print(f"  skipped (robots.txt): {url}")
            return None
        wait = DELAY_SECONDS - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()
        try:
            resp = self.session.get(url, timeout=TIMEOUT)
        except requests.RequestException as exc:
            print(f"  error {exc!r}: {url}")
            return None
        if resp.status_code != 200:
            print(f"  HTTP {resp.status_code}: {url}")
            return None
        return resp.text


def list_destinations(web: PoliteSession) -> dict[str, str]:
    """Return {destination name: absolute URL} from the sitemap letter pages."""
    destinations: dict[str, str] = {}
    for letter in string.ascii_uppercase:
        page_url = f"{BASE_URL}/sitemap/{letter}"
        html = web.get_html(page_url)
        if not html:
            continue
        soup = BeautifulSoup(html, "html.parser")
        for li in soup.select("li.CatDestList a[href]"):
            href = li["href"]
            if "cheap-flights" not in href:
                continue
            name_li = li.find_parent("li").find_previous_sibling("li", class_="CatDest")
            name = name_li.get_text(strip=True) if name_li else li.get_text(strip=True)
            destinations[name] = urljoin(page_url, href)
        print(f"sitemap {letter}: {len(destinations)} destinations so far")
    return destinations


def parse_deals(html: str, name: str, url: str, scraped_at: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for card in soup.select(".blogpost-summary"):
        price_el = card.select_one(".from-price")
        title_el = card.select_one(".blogpost-summary-title")
        date_el = card.select_one(".text-secondary")
        badge_el = title_el.select_one(".badge") if title_el else None
        badge = badge_el.get_text(strip=True) if badge_el else ""
        if badge_el:
            badge_el.extract()  # keep the title text clean
        rows.append(
            {
                "destination_name": name,
                "destination_url": url,
                "card_price": price_el.get_text(" ", strip=True) if price_el else "",
                "title": title_el.get_text(" ", strip=True) if title_el else "",
                "published": date_el.get_text(strip=True) if date_el else "",
                "expired_badge": badge,
                "scraped_at_utc": scraped_at,
            }
        )
    return rows


def main() -> None:
    web = PoliteSession()
    destinations = list_destinations(web)
    print(f"Found {len(destinations)} destination pages")

    scraped_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    all_rows: list[dict] = []
    for i, (name, url) in enumerate(sorted(destinations.items()), start=1):
        html = web.get_html(url)
        if html:
            rows = parse_deals(html, name, url, scraped_at)
            all_rows.extend(rows)
        if i % 25 == 0:
            print(f"{i}/{len(destinations)} pages, {len(all_rows)} deals")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} deals from {len(destinations)} pages to {OUT_FILE}")


if __name__ == "__main__":
    main()
