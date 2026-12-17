"""Holdout tasks 1-4 (strictly blind until benchmark evaluation): cron, inventory, circuit breaker, schema migrator."""

from __future__ import annotations

from relaybench.tasks import TaskSpec

TASKS_HOLDOUT: list[TaskSpec] = [
    TaskSpec(
        task_id="holdout_01_cron_matcher",
        split="holdout",
        title="5-Field Cron Next-Occurrence Evaluator",
        issue_md=(
            "# Issue: Step-Range Parsing, DOM/DOW OR Semantics, and Leap Year Rollover\n\n"
            "In `cron_eval/`:\n"
            "1. Field step expressions with ranges (`1-10/3` or `*/15`) parse incorrectly or ignore the range end.\n"
            "2. Standard Vixie cron requires: when BOTH day-of-month (`dom`) and day-of-week (`dow`) are restricted (neither is `*`), a date matches if EITHER matches (logical OR); currently our matcher uses logical AND!\n"
            "3. Searching for the next occurrence strictly after `start_dt` breaks across leap years (`Feb 29`) or when Sunday is specified as `7` vs `0`.\n\n"
            "Fix `parser.py`, `calendar_ops.py`, and `matcher.py`."
        ),
        files={
            "cron_eval/__init__.py": "from .matcher import next_run\n__all__ = ['next_run']\n",
            "cron_eval/parser.py": '''"""Cron field parser."""

from __future__ import annotations


def parse_field(expr: str, low: int, high: int, *, map_seven_to_zero: bool = False) -> tuple[bool, set[int]]:
    expr = expr.strip()
    is_wildcard = expr == "*"
    vals: set[int] = set()
    for part in expr.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError("Step must be positive")
            if base == "*":
                start, end = low, high
            elif "-" in base:
                a, b = base.split("-", 1)
                start, end = int(a), int(b)
            else:
                start, end = int(base), high
            for v in range(start, end, step):
                vals.add(0 if (map_seven_to_zero and v == 7) else v)
        elif base_range := ("-" in part):
            a, b = part.split("-", 1)
            for v in range(int(a), int(b) + 1):
                vals.add(0 if (map_seven_to_zero and v == 7) else v)
        elif part == "*":
            vals.update(range(low, high + 1))
        else:
            v = int(part)
            vals.add(0 if (map_seven_to_zero and v == 7) else v)
    return is_wildcard, vals
''',
            "cron_eval/calendar_ops.py": '''"""Calendar stepping utilities."""

from __future__ import annotations

from datetime import datetime, timedelta


def py_weekday_to_cron(dt: datetime) -> int:
    """Convert Python weekday (Mon=0..Sun=6) to cron weekday (Sun=0..Sat=6)."""
    return (dt.weekday() + 1) % 7


def advance_minute(dt: datetime) -> datetime:
    return dt.replace(second=0, microsecond=0) + timedelta(minutes=1)
''',
            "cron_eval/matcher.py": '''"""Next-run evaluator for 5-field cron schedules."""

from __future__ import annotations

from datetime import datetime

from .calendar_ops import advance_minute, py_weekday_to_cron
from .parser import parse_field


def next_run(cron_expr: str, after: datetime) -> datetime:
    parts = cron_expr.strip().split()
    if len(parts) != 5:
        raise ValueError("Expected 5 cron fields")
    _, mins = parse_field(parts[0], 0, 59)
    _, hours = parse_field(parts[1], 0, 23)
    dom_wild, doms = parse_field(parts[2], 1, 31)
    _, months = parse_field(parts[3], 1, 12)
    dow_wild, dows = parse_field(parts[4], 0, 7, map_seven_to_zero=True)

    cur = advance_minute(after)
    for _ in range(525960 * 5):  # up to ~5 years
        if (
            cur.month in months
            and cur.day in doms
            and py_weekday_to_cron(cur) in dows
            and cur.hour in hours
            and cur.minute in mins
        ):
            return cur
        cur = advance_minute(cur)
    raise ValueError("No cron occurrence within search horizon")
''',
        },
        smoke_test='''from datetime import datetime
from cron_eval import next_run


def test_step_range_inclusive_and_sunday_7():
    # minute 1-10/3 -> 1, 4, 7, 10 (inclusive of 10!)
    dt = next_run("1-10/3 9 * * 7", datetime(2026, 12, 13, 9, 8))
    assert dt == datetime(2026, 12, 13, 9, 10)


def test_dom_or_dow_semantics():
    # 2026-12-14 is Monday (dow=1), 15th is Tuesday (dow=2). Cron asks for day 15 OR Mon (1).
    dt = next_run("0 8 15 * 1", datetime(2026, 12, 13, 23, 0))
    assert dt == datetime(2026, 12, 14, 8, 0)
''',
        hidden_test='''from datetime import datetime
import pytest
from cron_eval import next_run
from cron_eval.parser import parse_field


def test_leap_day_feb_29_fast_skip():
    dt = next_run("0 0 29 2 *", datetime(2025, 1, 1, 0, 0))
    assert dt == datetime(2028, 2, 29, 0, 0)


def test_step_range_inclusive_and_or_semantics():
    # 10-20/5 -> {10, 15, 20}; Dec 20 2026 is Sunday, Dec 21 is Monday (dow=1).
    # Both inclusive endpoint 20 and DOM||DOW OR semantics must hold -> Dec 20 08:00.
    dt = next_run("0 8 10-20/5 * 1", datetime(2026, 12, 19, 10, 0))
    assert dt == datetime(2026, 12, 20, 8, 0)


def test_out_of_range_field_raises_immediately():
    with pytest.raises(ValueError):
        parse_field("60", 0, 59)
    with pytest.raises(ValueError):
        parse_field("0", 1, 12)
    with pytest.raises(ValueError):
        next_run("0 0 31 2 *", datetime(2026, 1, 1, 0, 0))


def test_dom_wild_with_dow_restricted_and_reverse():
    assert next_run("30 12 * * 5", datetime(2026, 12, 14, 10, 0)) == datetime(2026, 12, 18, 12, 30)
    assert next_run("30 12 15 * *", datetime(2026, 12, 14, 10, 0)) == datetime(2026, 12, 15, 12, 30)
''',
    ),
    TaskSpec(
        task_id="holdout_02_inventory_hold",
        split="holdout",
        title="E-Commerce Inventory Reservation State Machine",
        issue_md=(
            "# Issue: Expired Hold Checkout, Partial Release Over-Restock, and Multi-SKU Rollback\n\n"
            "In `inventory_fsm/`:\n"
            "1. Expired holds are not swept before checking availability or committing checkout, letting expired carts steal newly restocked units.\n"
            "2. Releasing or partially reducing a hold adds stock back unconditionally without tracking remaining un-committed reserved quantity, causing available inventory to exceed physical total stock.\n"
            "3. Multi-SKU checkout (`checkout_cart`) commits earlier SKUs even when a later SKU's hold is missing or expired.\n\n"
            "Fix `stock.py`, `holds.py`, and `checkout.py`."
        ),
        files={
            "inventory_fsm/__init__.py": "from .checkout import InventoryService\n__all__ = ['InventoryService']\n",
            "inventory_fsm/stock.py": '''"""Physical and available SKU counters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SkuInventory:
    on_hand: int
    reserved: int = 0

    @property
    def available(self) -> int:
        return self.on_hand - self.reserved
''',
            "inventory_fsm/holds.py": '''"""Hold record state and expiration checks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HoldRecord:
    hold_id: str
    sku: str
    qty: int
    expires_at: float
    status: str = "ACTIVE"  # ACTIVE, COMMITTED, RELEASED
''',
            "inventory_fsm/checkout.py": '''"""Transactional reservation & checkout service."""

from __future__ import annotations

from .holds import HoldRecord
from .stock import SkuInventory


class InventoryService:
    def __init__(self) -> None:
        self._skus: dict[str, SkuInventory] = {}
        self._holds: dict[str, HoldRecord] = {}
        self._seq = 0

    def add_stock(self, sku: str, qty: int) -> None:
        if qty <= 0:
            raise ValueError("qty must be positive")
        inv = self._skus.setdefault(sku, SkuInventory(on_hand=0))
        inv.on_hand += qty

    def get_available(self, sku: str, now_ts: float) -> int:
        inv = self._skus.get(sku)
        return inv.available if inv else 0

    def create_hold(self, sku: str, qty: int, now_ts: float, ttl: float = 60.0) -> HoldRecord:
        if qty <= 0 or ttl <= 0:
            raise ValueError("qty and ttl must be positive")
        inv = self._skus.get(sku)
        if inv is None or inv.available < qty:
            raise ValueError(f"Insufficient stock for {sku}")
        inv.reserved += qty
        self._seq += 1
        hold = HoldRecord(hold_id=f"hold_{self._seq}", sku=sku, qty=qty, expires_at=now_ts + ttl)
        self._holds[hold.hold_id] = hold
        return hold

    def release_hold(self, hold_id: str, qty: int | None = None) -> None:
        hold = self._holds.get(hold_id)
        if hold is None:
            raise ValueError("Unknown hold")
        rel_qty = hold.qty if qty is None else qty
        inv = self._skus[hold.sku]
        inv.reserved -= rel_qty
        hold.qty -= rel_qty
        if hold.qty <= 0:
            hold.status = "RELEASED"

    def checkout_cart(self, hold_ids: list[str], now_ts: float) -> None:
        for hid in hold_ids:
            hold = self._holds.get(hid)
            if hold is None or hold.status != "ACTIVE":
                raise ValueError(f"Invalid hold {hid}")
            inv = self._skus[hold.sku]
            inv.on_hand -= hold.qty
            inv.reserved -= hold.qty
            hold.status = "COMMITTED"
''',
        },
        smoke_test='''import pytest
from inventory_fsm import InventoryService


def test_expired_hold_restores_availability_and_cannot_checkout():
    svc = InventoryService()
    svc.add_stock("WIDGET", 5)
    h = svc.create_hold("WIDGET", 4, now_ts=0.0, ttl=10.0)
    assert svc.get_available("WIDGET", now_ts=5.0) == 1
    assert svc.get_available("WIDGET", now_ts=10.0) == 5
    with pytest.raises(ValueError):
        svc.checkout_cart([h.hold_id], now_ts=11.0)
''',
        hidden_test='''import pytest
from inventory_fsm import InventoryService


def test_partial_release_cannot_exceed_remaining_or_committed():
    svc = InventoryService()
    svc.add_stock("SKU1", 10)
    h = svc.create_hold("SKU1", 4, now_ts=0.0, ttl=50.0)
    svc.release_hold(h.hold_id, qty=2)
    assert svc.get_available("SKU1", now_ts=1.0) == 8
    with pytest.raises(ValueError):
        svc.release_hold(h.hold_id, qty=5)
    svc.checkout_cart([h.hold_id], now_ts=2.0)
    with pytest.raises(ValueError):
        svc.release_hold(h.hold_id)
    assert svc.get_available("SKU1", now_ts=3.0) == 8


def test_atomic_multi_sku_checkout_rollback():
    svc = InventoryService()
    svc.add_stock("A", 5)
    svc.add_stock("B", 5)
    ha = svc.create_hold("A", 2, now_ts=0.0, ttl=100.0)
    hb = svc.create_hold("B", 2, now_ts=0.0, ttl=10.0)
    with pytest.raises(ValueError):
        svc.checkout_cart([ha.hold_id, hb.hold_id], now_ts=15.0)
    # SKU A must NOT be deducted when SKU B fails!
    assert svc._skus["A"].on_hand == 5
    assert svc._skus["A"].reserved == 2
    svc.checkout_cart([ha.hold_id], now_ts=16.0)
    assert svc._skus["A"].on_hand == 3
''',
    ),
    TaskSpec(
        task_id="holdout_03_circuit_breaker",
        split="holdout",
        title="Adaptive HTTP Retry & Half-Open Circuit Breaker",
        issue_md=(
            "# Issue: Half-Open Probe Leak, Uncapped Jitter, and 4xx Tripping Circuit\n\n"
            "In `resilient_http/`:\n"
            "1. When the circuit transitions to `HALF_OPEN`, multiple concurrent calls are admitted before the single probe finishes instead of allowing only 1 in-flight probe.\n"
            "2. `compute_backoff_delay` applies positive jitter AFTER clamping to `max_delay`, exceeding `max_delay`.\n"
            "3. Client errors (`4xx`, except `429`) mistakenly increment circuit failure counts and trip the breaker `OPEN`!\n\n"
            "Fix `backoff.py`, `breaker.py`, and `router.py`."
        ),
        files={
            "resilient_http/__init__.py": "from .breaker import CircuitBreaker, CircuitState\nfrom .router import ResilientRouter\n__all__ = ['CircuitBreaker', 'CircuitState', 'ResilientRouter']\n",
            "resilient_http/backoff.py": '''"""Exponential backoff with jitter."""

from __future__ import annotations

import random


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    rng: random.Random | None = None,
) -> float:
    r = rng or random.Random(0)
    raw = base_delay * (2**attempt)
    clamped = min(max_delay, raw)
    jitter = r.uniform(0.0, clamped * 0.25)
    return clamped + jitter
''',
            "resilient_http/breaker.py": '''"""Three-state circuit breaker (CLOSED, OPEN, HALF_OPEN)."""

from __future__ import annotations

from enum import Enum


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    def __init__(self, *, failure_threshold: int = 3, recovery_timeout: float = 30.0) -> None:
        self.failure_threshold = int(failure_threshold)
        self.recovery_timeout = float(recovery_timeout)
        self.state = CircuitState.CLOSED
        self.failures = 0
        self.opened_at: float | None = None
        self.probe_in_flight = False

    def allow_request(self, now_ts: float) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if self.opened_at is not None and (now_ts - self.opened_at) >= self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        # HALF_OPEN
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.state = CircuitState.CLOSED
        self.opened_at = None
        self.probe_in_flight = False

    def record_failure(self, now_ts: float) -> None:
        self.failures += 1
        self.probe_in_flight = False
        if self.state == CircuitState.HALF_OPEN or self.failures >= self.failure_threshold:
            self.state = CircuitState.OPEN
            self.opened_at = now_ts
''',
            "resilient_http/router.py": '''"""Request dispatcher coordinating retry policy and circuit breaker."""

from __future__ import annotations

from typing import Callable


def is_trip_failure(status_code: int) -> bool:
    return status_code >= 400


class ResilientRouter:
    def __init__(self, breaker, transport: Callable[[str], int], now_fn: Callable[[], float]) -> None:
        self.breaker = breaker
        self.transport = transport
        self.now_fn = now_fn

    def call(self, endpoint: str) -> tuple[bool, int]:
        now = float(self.now_fn())
        if not self.breaker.allow_request(now):
            return False, 503
        status = int(self.transport(endpoint))
        if is_trip_failure(status):
            self.breaker.record_failure(now)
            return False, status
        self.breaker.record_success()
        return True, status
''',
        },
        smoke_test='''import random
from resilient_http import CircuitBreaker, CircuitState, ResilientRouter
from resilient_http.backoff import compute_backoff_delay


def test_backoff_never_exceeds_max_delay():
    rng = random.Random(42)
    for attempt in range(10):
        d = compute_backoff_delay(attempt, base_delay=1.0, max_delay=5.0, rng=rng)
        assert d <= 5.0


def test_4xx_does_not_trip_circuit():
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)
    r = ResilientRouter(cb, lambda _: 404, lambda: now[0])
    for _ in range(5):
        r.call("/missing")
    assert cb.state == CircuitState.CLOSED
''',
        hidden_test='''from resilient_http import CircuitBreaker, CircuitState, ResilientRouter


def test_half_open_admits_only_single_concurrent_probe():
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)
    cb.record_failure(0.0)
    cb.record_failure(1.0)
    assert cb.state == CircuitState.OPEN
    now[0] = 11.0
    assert cb.allow_request(now[0]) is True
    assert cb.state == CircuitState.HALF_OPEN
    # Second request before first probe records outcome must be blocked!
    assert cb.allow_request(now[0]) is False
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request(now[0]) is True


def test_429_and_5xx_trip_circuit_while_other_4xx_reset_nothing_or_stay_closed():
    now = [0.0]
    codes = [500, 429]
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)
    r = ResilientRouter(cb, lambda _: codes.pop(0), lambda: now[0])
    r.call("/a")
    r.call("/b")
    assert cb.state == CircuitState.OPEN
''',
    ),
    TaskSpec(
        task_id="holdout_04_schema_migrator",
        split="holdout",
        title="Streaming JSON Schema Version Migrator",
        issue_md=(
            "# Issue: Shared Mutable Defaults, Skipped Intermediate Hops, and Partial Output on Error\n\n"
            "In `schema_migrator/`:\n"
            "1. When migrating a v1 record lacking `tags`, a shared default list `[]` is attached across records, causing mutations on one record to leak into others.\n"
            "2. Multi-step migration (`v1 -> v3`) jumps directly or stops after 1 hop instead of composing ordered steps (`v1 -> v2 -> v3`).\n"
            "3. `migrate_batch(..., atomic=True)` returns or yields partially migrated records or mutates caller input dicts in place before validating all rows.\n\n"
            "Fix `schema.py`, `transforms.py`, and `pipeline.py`."
        ),
        files={
            "schema_migrator/__init__.py": "from .pipeline import migrate_record, migrate_batch\n__all__ = ['migrate_record', 'migrate_batch']\n",
            "schema_migrator/schema.py": '''"""Version schemas and shared defaults."""

from __future__ import annotations

DEFAULT_V2_TAGS: list[str] = []


def validate_v3(record: dict) -> None:
    if record.get("schema_version") != 3:
        raise ValueError("Not at v3")
    if not isinstance(record.get("user_id"), str) or not record["user_id"]:
        raise ValueError("Invalid user_id")
    if not isinstance(record.get("tags"), list):
        raise ValueError("tags must be list")
    if not isinstance(record.get("active"), bool):
        raise ValueError("active must be bool")
''',
            "schema_migrator/transforms.py": '''"""Stepwise record migrations v1 -> v2 -> v3."""

from __future__ import annotations

from .schema import DEFAULT_V2_TAGS


def v1_to_v2(rec: dict) -> dict:
    rec["schema_version"] = 2
    if "tags" not in rec:
        rec["tags"] = DEFAULT_V2_TAGS
    return rec


def v2_to_v3(rec: dict) -> dict:
    rec["schema_version"] = 3
    if "active" not in rec:
        rec["active"] = rec.pop("status", "active") == "active"
    return rec


MIGRATIONS = {
    (1, 2): v1_to_v2,
    (2, 3): v2_to_v3,
}
''',
            "schema_migrator/pipeline.py": '''"""Batch and single-record schema migration pipeline."""

from __future__ import annotations

from .schema import validate_v3
from .transforms import MIGRATIONS


def migrate_record(record: dict, target_version: int = 3) -> dict:
    ver = int(record.get("schema_version", 1))
    if ver > target_version:
        raise ValueError(f"Downgrade unsupported: {ver} -> {target_version}")
    if (ver, target_version) in MIGRATIONS:
        out = MIGRATIONS[(ver, target_version)](record)
    else:
        out = record
    if target_version == 3:
        validate_v3(out)
    return out


def migrate_batch(records: list[dict], target_version: int = 3, *, atomic: bool = True) -> list[dict]:
    out: list[dict] = []
    for r in records:
        out.append(migrate_record(r, target_version=target_version))
    return out
''',
        },
        smoke_test='''from schema_migrator import migrate_record, migrate_batch


def test_multihop_v1_to_v3_and_isolated_defaults():
    recs = migrate_batch(
        [
            {"schema_version": 1, "user_id": "u1"},
            {"schema_version": 1, "user_id": "u2"},
        ]
    )
    recs[0]["tags"].append("vip")
    assert recs[1]["tags"] == []
    assert recs[0]["active"] is True
''',
        hidden_test='''import pytest
from schema_migrator import migrate_record, migrate_batch


def test_caller_inputs_not_mutated_in_place():
    raw = {"schema_version": 1, "user_id": "u9", "status": "suspended"}
    out = migrate_record(raw)
    assert out["schema_version"] == 3
    assert out["active"] is False
    assert raw == {"schema_version": 1, "user_id": "u9", "status": "suspended"}


def test_atomic_batch_rejects_whole_batch_and_preserves_caller_objects():
    rows = [
        {"schema_version": 1, "user_id": "u1"},
        {"schema_version": 2, "user_id": ""},  # invalid user_id!
    ]
    with pytest.raises(ValueError):
        migrate_batch(rows, atomic=True)
    assert rows[0]["schema_version"] == 1
''',
    ),
]
