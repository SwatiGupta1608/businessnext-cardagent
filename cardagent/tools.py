"""Supplied tool contracts (data/tools.md), implemented against data/accounts.json.

get_account_state(customer_id) keeps the contract signature; the keyword-only
arguments exist so tests and the CLI can make latency and timeouts deterministic.
"""
from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .retrieval import CORPUS_DIR
from .routing import load_routes
from .store import ServiceRequestStore, StoreError

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ACCOUNTS_PATH = DATA_DIR / "accounts.json"
DEFAULT_STORE = ROOT / "var" / "service_requests.db"

LATENCY_S = 0.4          # tools.md: simulates a 400ms latency
TIMEOUT_RATE = 1 / 12    # tools.md: fails roughly 1 call in 12


class CustomerNotFound(Exception):
    pass


class UpstreamTimeout(Exception):
    pass


class InvalidCategory(Exception):
    pass


class RequestNotSaved(Exception):
    """The request could not be persisted; no request exists and no receipt is issued."""


def get_account_state(
    customer_id: str,
    *,
    rng: Optional[random.Random] = None,
    latency_s: float = LATENCY_S,
    timeout_rate: float = TIMEOUT_RATE,
    accounts_path: Path = ACCOUNTS_PATH,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    rng = rng or random.Random()
    sleep(latency_s)
    if rng.random() < timeout_rate:
        raise UpstreamTimeout("get_account_state timed out")
    accounts = json.loads(Path(accounts_path).read_text(encoding="utf-8"))
    if customer_id not in accounts:
        raise CustomerNotFound(customer_id)
    return dict(accounts[customer_id])


def raise_service_request(
    customer_id: str,
    category: str,
    summary: str,
    *,
    store_path: Path = DEFAULT_STORE,
    corpus_dir: Path = CORPUS_DIR,
    accounts_path: Path = ACCOUNTS_PATH,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict:
    """tools.md contract: returns {"request_id", "queue", "sla_hours"}.

    `category` must be a queue named in POL-SVC-006 (parsed at call time);
    anything else raises InvalidCategory - it does not guess. Validation happens
    before any write, and the receipt is built from the row read back after commit.
    sla_hours conversion is documented in routing.py.
    """
    routes = load_routes(corpus_dir)
    if category not in routes:
        raise InvalidCategory(category)
    accounts = json.loads(Path(accounts_path).read_text(encoding="utf-8"))
    if customer_id not in accounts:
        raise CustomerNotFound(customer_id)
    if not summary or not summary.strip():
        raise ValueError("summary is required")
    route = routes[category]
    try:
        row = ServiceRequestStore(store_path).save(
            customer_id, route.queue, route.sla_hours, summary.strip(),
            now().isoformat(timespec="seconds"))
    except StoreError as e:
        raise RequestNotSaved(str(e)) from e
    return {"request_id": row["request_id"], "queue": row["queue"],
            "sla_hours": row["sla_hours"]}
