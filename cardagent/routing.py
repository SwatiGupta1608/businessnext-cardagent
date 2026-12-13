"""Service-request queues, parsed from POL-SVC-006 at runtime (never hard-coded).

SLA conversion (sla_hours)
--------------------------
POL-SVC-006 states some SLAs in hours ("4 hours") and some in working days
("2 working days"). tools.md requires an integer `sla_hours`, so:

    N hours         -> N
    N working day(s) -> N * WORKING_DAY_HOURS  (24)

This is a nominal figure: it does not model weekends or public holidays, so
"2 working days" raised on a Friday can take longer than 48 calendar hours.
Customer messages therefore always quote the policy's own wording (`sla_text`),
never the converted hours.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from .retrieval import CORPUS_DIR, load_corpus

ROUTING_DOC = "POL-SVC-006"
WORKING_DAY_HOURS = 24

_ROW_RE = re.compile(
    r"^(?P<label>.+?)\s*->\s*(?P<queue>[A-Z][A-Z_]+),\s*SLA\s+"
    r"(?P<sla>\d+\s+(?:hours?|working days?))\b")
_FALLBACK_RE = re.compile(
    r"routed to (?P<queue>[A-Z][A-Z_]+) and must be reviewed by a human within "
    r"(?P<sla>\d+\s+working days?)\b")


@dataclass(frozen=True)
class Route:
    queue: str
    label: str           # intent category as worded in the policy
    sla_text: str        # policy wording, used in customer messages
    sla_hours: int       # nominal conversion, used in the tool receipt
    chunk_id: str        # citation for this routing rule
    fallback: bool = False


def sla_to_hours(sla_text: str) -> int:
    n, unit = sla_text.split(None, 1)
    if unit.startswith("hour"):
        return int(n)
    if unit.startswith("working day"):
        return int(n) * WORKING_DAY_HOURS
    raise ValueError(f"unrecognised SLA wording: {sla_text!r}")


def load_routes(corpus_dir: Path = CORPUS_DIR) -> Dict[str, Route]:
    routes: Dict[str, Route] = {}
    for c in load_corpus(corpus_dir):
        if c.doc_id != ROUTING_DOC or not c.authoritative:
            continue
        m = _ROW_RE.search(c.text) if c.kind == "list_item" else None
        if m:
            routes[m["queue"]] = Route(m["queue"], m["label"].strip(), m["sla"],
                                       sla_to_hours(m["sla"]), c.chunk_id)
            continue
        m = _FALLBACK_RE.search(c.text)
        if m:
            routes[m["queue"]] = Route(m["queue"], "cannot be categorised with confidence",
                                       m["sla"], sla_to_hours(m["sla"]), c.chunk_id,
                                       fallback=True)
    return routes


def route_for_label(routes: Dict[str, Route], phrase: str) -> Optional[Route]:
    """Find the queue whose policy label contains `phrase` (e.g. 'card block')."""
    for r in routes.values():
        if phrase.lower() in r.label.lower():
            return r
    return None


def fallback_route(routes: Dict[str, Route]) -> Optional[Route]:
    return next((r for r in routes.values() if r.fallback), None)
