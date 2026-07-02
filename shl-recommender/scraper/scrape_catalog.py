"""
scrape_catalog.py
------------------
Scrapes the SHL Individual Test Solutions catalog and writes data/catalog.json
in the shape app/catalog.py expects.

This is NOT run by the API service at request time — run it once (or on a
schedule) wherever you have outbound internet access, then deploy the
resulting catalog.json alongside the API. (The sandbox this project was
authored in has no outbound access to shl.com, which is why data/catalog.json
ships with a smaller, hand-verified seed sample — run this script for the
full ~370+ item catalog before submitting.)

Usage:
    python scraper/scrape_catalog.py --out data/catalog.json

What it does:
    1. Paginate https://www.shl.com/products/product-catalog/?start=N&type=1
       (type=1 = "Individual Test Solutions" — Pre-packaged Job Solutions,
       type=2, are explicitly out of scope per the assignment) until the
       pagination control stops advancing.
    2. For each listing row, capture name, url, and the Test Type letters
       (A/B/C/D/E/K/P/S — see app/catalog.py for what they expand to).
    3. Visit each item's own page to pull its description paragraph and the
       job levels it applies to, since the listing table doesn't carry those.
    4. Write everything to a single JSON file.

Politeness: this scrapes ~370 listing rows + ~370 detail pages. We rate-limit
between detail-page requests and retry transient failures so as not to hammer
shl.com, and so a single flaky request doesn't kill the whole run.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("scrape_catalog")

BASE = "https://www.shl.com"
LISTING_URL = f"{BASE}/products/product-catalog/"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SHLCatalogResearchBot/1.0)"}

PAGE_SIZE = 12          # observed rows-per-page on the listing table
INDIVIDUAL_TYPE = 1     # "Individual Test Solutions" — Pre-packaged Job Solutions is type=2
REQUEST_DELAY_SECONDS = 0.5
MAX_RETRIES = 3


@dataclass
class ListingRow:
    name: str
    url: str
    test_type: str
    remote_testing: bool = False
    adaptive_irt: bool = False


@dataclass
class CatalogEntry(ListingRow):
    description: str = ""
    job_levels: list[str] = field(default_factory=list)


def _get(url: str, params: dict | None = None) -> BeautifulSoup:
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "lxml")
        except requests.RequestException as e:
            last_exc = e
            logger.warning("Request failed (attempt %d/%d) for %s: %s", attempt, MAX_RETRIES, url, e)
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Giving up on {url} after {MAX_RETRIES} attempts") from last_exc


def fetch_listing_page(start: int) -> list[ListingRow]:
    """Parse one page of the 'Individual Test Solutions' table."""
    soup = _get(LISTING_URL, params={"start": start, "type": INDIVIDUAL_TYPE})

    rows: list[ListingRow] = []
    # The page has two tables (Pre-packaged Job Solutions, Individual Test
    # Solutions); the one we want is the one whose header says "Individual
    # Test Solutions". We find it by header text rather than position, since
    # table order isn't guaranteed to stay fixed.
    for table in soup.find_all("table"):
        header_text = table.get_text(" ", strip=True).lower()
        if "individual test solutions" not in header_text:
            continue
        for tr in table.find_all("tr"):
            link = tr.find("a", href=True)
            if not link:
                continue
            cells = tr.find_all("td")
            if not cells:
                continue
            name = link.get_text(strip=True)
            url = link["href"]
            if url.startswith("/"):
                url = BASE + url

            test_type = ""
            if cells:
                test_type = cells[-1].get_text(" ", strip=True)

            remote = bool(tr.select_one("td:nth-of-type(2) span.catalogue__circle.-yes"))
            adaptive = bool(tr.select_one("td:nth-of-type(3) span.catalogue__circle.-yes"))

            rows.append(ListingRow(name=name, url=url, test_type=test_type,
                                    remote_testing=remote, adaptive_irt=adaptive))
    return rows


def fetch_all_listing_rows() -> list[ListingRow]:
    """Walk pagination until a page comes back with no new rows."""
    all_rows: dict[str, ListingRow] = {}
    start = 0
    while True:
        logger.info("Fetching listing page start=%d", start)
        page_rows = fetch_listing_page(start)
        if not page_rows:
            logger.info("No rows at start=%d — assuming end of pagination", start)
            break

        new_count = 0
        for row in page_rows:
            if row.url not in all_rows:
                all_rows[row.url] = row
                new_count += 1

        if new_count == 0:
            logger.info("Page at start=%d had no new rows — stopping", start)
            break

        start += PAGE_SIZE
        time.sleep(REQUEST_DELAY_SECONDS)

    logger.info("Collected %d unique listing rows", len(all_rows))
    return list(all_rows.values())


def fetch_detail(row: ListingRow) -> CatalogEntry:
    """Fetch description + job levels from an item's own catalog page."""
    try:
        soup = _get(row.url)
    except RuntimeError as e:
        logger.warning("Could not fetch detail page for %s: %s — keeping listing data only", row.name, e)
        return CatalogEntry(**row.__dict__)

    description = ""
    # The description lives in the main product description block; SHL's
    # markup has shifted over time, so we try a couple of selectors and fall
    # back to the first substantial paragraph on the page.
    desc_node = soup.select_one(".product-catalogue-description, .product-description, article p")
    if desc_node:
        description = desc_node.get_text(" ", strip=True)
    if not description:
        for p in soup.find_all("p"):
            text = p.get_text(" ", strip=True)
            if len(text) > 60:
                description = text
                break

    job_levels: list[str] = []
    levels_node = soup.find(string=lambda s: s and "Job level" in s)
    if levels_node and levels_node.parent:
        sibling_text = levels_node.parent.find_next(["p", "div", "td"])
        if sibling_text:
            job_levels = [t.strip() for t in sibling_text.get_text(",", strip=True).split(",") if t.strip()]

    return CatalogEntry(
        name=row.name,
        url=row.url,
        test_type=row.test_type,
        remote_testing=row.remote_testing,
        adaptive_irt=row.adaptive_irt,
        description=description,
        job_levels=job_levels,
    )


def scrape(fetch_details: bool = True) -> list[CatalogEntry]:
    rows = fetch_all_listing_rows()
    if not fetch_details:
        return [CatalogEntry(**row.__dict__) for row in rows]

    entries: list[CatalogEntry] = []
    for i, row in enumerate(rows, start=1):
        logger.info("[%d/%d] Fetching detail: %s", i, len(rows), row.name)
        entries.append(fetch_detail(row))
        time.sleep(REQUEST_DELAY_SECONDS)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/catalog.json", help="Output JSON path")
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Skip per-item detail page fetches (faster, but no descriptions/job_levels — "
        "retrieval quality will suffer since TF-IDF then only has names + test types to match on).",
    )
    args = parser.parse_args()

    entries = scrape(fetch_details=not args.no_details)

    payload = [
        {
            "name": e.name,
            "url": e.url,
            "test_type": e.test_type,
            "description": e.description,
            "job_levels": e.job_levels,
            "remote_testing": e.remote_testing,
            "adaptive_irt": e.adaptive_irt,
        }
        for e in entries
    ]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info("Wrote %d catalog entries to %s", len(payload), args.out)


if __name__ == "__main__":
    main()
