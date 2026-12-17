"""Dev tasks 1-4: multi-tenant rate limiter, double-entry ledger, DAG scheduler, TTL LRU cache."""

from __future__ import annotations

from relaybench.tasks import TaskSpec

TASKS_DEV_PART1: list[TaskSpec] = [
    TaskSpec(
        task_id="dev_01_token_bucket",
        split="dev",
        title="Multi-Tenant Token Bucket Rate Limiter",
        issue_md=(
            "# Issue: Tenant Token Bucket Burst Overflow, Truncated Refills, and Clock Skew\n\n"
            "In our multi-tenant API gateway (`rate_limiter/`):\n"
            "1. Newly initialized or refilled buckets appear to allow more tokens than `capacity` or lose fractional tokens under slow refill rates (`int` truncation during refill math).\n"
            "2. Different tenants occasionally interfere with each other when sharing default policy configuration, or reject fractional `0.5` token weights inconsistently.\n"
            "3. When monotonic clock samples regress slightly (virtualized VM clock skew), the bucket state corrupts instead of clamping elapsed delta to `0.0`.\n\n"
            "Investigate all modules in `rate_limiter/` and fix the underlying defects without altering the public signatures."
        ),
        files={
            "rate_limiter/__init__.py": "from .limiter import RateLimiter, QuotaDecision\n__all__ = ['RateLimiter', 'QuotaDecision']\n",
            "rate_limiter/clock.py": '''"""Monotonic clock abstraction and elapsed-delta helpers."""

from __future__ import annotations


class ManualClock:
    """Deterministic clock for testing and simulated gateway ticks."""

    def __init__(self, initial: float = 0.0) -> None:
        self._now = float(initial)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now

    def set_time(self, timestamp: float) -> None:
        self._now = float(timestamp)


def elapsed_since(last_ts: float, current_ts: float) -> float:
    """Compute elapsed seconds since last_ts."""
    return current_ts - last_ts
''',
            "rate_limiter/store.py": '''"""In-memory per-tenant bucket storage and quota rules."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TenantPolicy:
    capacity: float
    refill_per_sec: float


@dataclass
class BucketState:
    tokens: float
    last_refill: float
    headers: dict[str, int] = field(default_factory=dict)


class BucketStore:
    def __init__(self, default_policy: TenantPolicy, overrides: dict[str, TenantPolicy] | None = None) -> None:
        self.default_policy = default_policy
        self.overrides = dict(overrides or {})
        self._buckets: dict[str, BucketState] = {}

    def policy_for(self, tenant_id: str) -> TenantPolicy:
        return self.overrides.get(tenant_id, self.default_policy)

    def get_or_create(self, tenant_id: str, now_ts: float) -> BucketState:
        if tenant_id not in self._buckets:
            policy = self.policy_for(tenant_id)
            self._buckets[tenant_id] = BucketState(tokens=float(policy.capacity), last_refill=now_ts)
        return self._buckets[tenant_id]

    def clear_tenant(self, tenant_id: str) -> None:
        self._buckets.pop(tenant_id, None)
''',
            "rate_limiter/limiter.py": '''"""Multi-tenant token bucket admission controller."""

from __future__ import annotations

from dataclasses import dataclass

from .clock import ManualClock, elapsed_since
from .store import BucketStore, TenantPolicy


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    remaining: float
    retry_after: float


class RateLimiter:
    """Token-bucket rate limiter supporting weighted consumption per tenant."""

    def __init__(
        self,
        capacity: float = 10.0,
        refill_per_sec: float = 2.0,
        *,
        clock: ManualClock | None = None,
        tenant_overrides: dict[str, TenantPolicy] | None = None,
    ) -> None:
        if capacity <= 0 or refill_per_sec <= 0:
            raise ValueError("capacity and refill_per_sec must be positive")
        self.clock = clock or ManualClock()
        self.store = BucketStore(TenantPolicy(capacity=float(capacity), refill_per_sec=float(refill_per_sec)), tenant_overrides)

    def allow(self, tenant_id: str, cost: float = 1.0) -> QuotaDecision:
        if cost <= 0:
            raise ValueError("cost must be positive")
        now_ts = self.clock.now()
        policy = self.store.policy_for(tenant_id)
        state = self.store.get_or_create(tenant_id, now_ts)

        dt = elapsed_since(state.last_refill, now_ts)
        added = int(dt * policy.refill_per_sec)
        state.tokens = state.tokens + added
        state.last_refill = now_ts

        if cost > policy.capacity:
            return QuotaDecision(allowed=False, remaining=round(state.tokens, 6), retry_after=float("inf"))

        if state.tokens >= cost:
            state.tokens -= cost
            return QuotaDecision(allowed=True, remaining=round(state.tokens, 6), retry_after=0.0)

        deficit = cost - state.tokens
        retry_after = deficit / policy.refill_per_sec
        return QuotaDecision(allowed=False, remaining=round(state.tokens, 6), retry_after=round(retry_after, 6))
''',
        },
        smoke_test='''from rate_limiter import RateLimiter
from rate_limiter.clock import ManualClock


def test_capacity_cap_and_fractional_refill():
    clk = ManualClock(0.0)
    lim = RateLimiter(capacity=5.0, refill_per_sec=1.0, clock=clk)
    clk.advance(100.0)
    d1 = lim.allow("t1", cost=1.0)
    assert d1.allowed is True
    assert d1.remaining <= 4.0


def test_subsecond_refill_accumulates():
    clk = ManualClock(0.0)
    lim = RateLimiter(capacity=2.0, refill_per_sec=2.0, clock=clk)
    assert lim.allow("t2", cost=2.0).allowed is True
    clk.advance(0.25)
    assert lim.allow("t2", cost=0.5).allowed is False
    clk.advance(0.25)
    d = lim.allow("t2", cost=1.0)
    assert d.allowed is True
''',
        hidden_test='''import math
import pytest
from rate_limiter import RateLimiter
from rate_limiter.clock import ManualClock
from rate_limiter.store import TenantPolicy


def test_clock_skew_backwards_does_not_reduce_tokens_or_corrupt_last_ts():
    clk = ManualClock(100.0)
    lim = RateLimiter(capacity=4.0, refill_per_sec=1.0, clock=clk)
    assert lim.allow("alpha", 3.0).allowed is True
    clk.set_time(95.0)  # skew backwards by 5s
    d = lim.allow("alpha", 1.0)
    assert d.allowed is True
    assert d.remaining >= 0.0
    clk.set_time(98.0)  # forward relative to 95, still behind 100
    d2 = lim.allow("alpha", 1.0)
    assert d2.allowed is False
    assert d2.retry_after > 0.0


def test_fractional_refill_never_truncates_across_many_micro_ticks():
    clk = ManualClock(0.0)
    lim = RateLimiter(capacity=10.0, refill_per_sec=1.0, clock=clk)
    assert lim.allow("micro", 10.0).allowed is True
    for _ in range(10):
        clk.advance(0.1)
    d = lim.allow("micro", 1.0)
    assert d.allowed is True
    assert math.isclose(d.remaining, 0.0, abs_tol=1e-6)


def test_tenant_override_isolation_and_retry_after():
    clk = ManualClock(0.0)
    lim = RateLimiter(
        capacity=5.0,
        refill_per_sec=1.0,
        clock=clk,
        tenant_overrides={"vip": TenantPolicy(capacity=20.0, refill_per_sec=10.0)},
    )
    assert lim.allow("vip", 15.0).allowed is True
    assert lim.allow("free", 6.0).allowed is False
    assert lim.allow("vip", 6.0).allowed is False
    d_retry = lim.allow("vip", 6.0)
    assert math.isclose(d_retry.retry_after, 0.1, abs_tol=1e-6)


def test_idle_refill_respects_capacity_cap_without_accumulation():
    clk = ManualClock(0.0)
    lim = RateLimiter(capacity=3.0, refill_per_sec=5.0, clock=clk)
    assert lim.allow("burst", 1.0).allowed is True
    clk.advance(50.0)
    d = lim.allow("burst", 3.0)
    assert d.allowed is True
    assert math.isclose(d.remaining, 0.0, abs_tol=1e-6)
''',
    ),
    TaskSpec(
        task_id="dev_02_ledger_reconcile",
        split="dev",
        title="Double-Entry Ledger Reconciliation & Rollback",
        issue_md=(
            "# Issue: Float Rounding Drift, Broken Idempotency, and Partial Rollback Leak\n\n"
            "Our accounting core (`ledger_core/`) is failing financial audits:\n"
            "1. Posting multi-currency or fractional transfers causes penny rounding drift (`0.1 + 0.2 != 0.3` float arithmetic).\n"
            "2. Reusing an `idempotency_key` with different transfer parameters silently returns the old transaction instead of raising `ValueError`, whereas identical retries must replay idempotently without double-debiting.\n"
            "3. In `batch_transfer`, if a later entry fails (e.g., insufficient balance when `allow_overdraft=False`), earlier debits in the same batch stay mutated in account balances instead of rolling back atomically.\n\n"
            "Fix all three subsystems cleanly across `currency.py`, `ledger.py`, and `reconcile.py`."
        ),
        files={
            "ledger_core/__init__.py": "from .ledger import Ledger, TransferRequest, LedgerEntry\nfrom .reconcile import reconcile_totals\n__all__ = ['Ledger', 'TransferRequest', 'LedgerEntry', 'reconcile_totals']\n",
            "ledger_core/currency.py": '''"""Currency quantization and float-free minor unit conversions."""

from __future__ import annotations

CURRENCY_SCALES = {"USD": 100, "EUR": 100, "JPY": 1, "TWD": 100}


def to_minor_units(amount: float | str, currency: str = "USD") -> float:
    scale = CURRENCY_SCALES.get(currency.upper())
    if scale is None:
        raise ValueError(f"Unsupported currency: {currency}")
    return float(amount) * scale


def from_minor_units(units: float, currency: str = "USD") -> float:
    scale = CURRENCY_SCALES.get(currency.upper())
    if scale is None:
        raise ValueError(f"Unsupported currency: {currency}")
    return units / scale
''',
            "ledger_core/ledger.py": '''"""Double-entry ledger with idempotency and batch transfers."""

from __future__ import annotations

from dataclasses import dataclass
from .currency import to_minor_units, from_minor_units


@dataclass(frozen=True)
class TransferRequest:
    src: str
    dst: str
    amount: str | float
    currency: str = "USD"
    idempotency_key: str | None = None


@dataclass(frozen=True)
class LedgerEntry:
    tx_id: str
    src: str
    dst: str
    minor_units: int | float
    currency: str
    idempotency_key: str | None = None


class Ledger:
    def __init__(self) -> None:
        self._balances: dict[tuple[str, str], float] = {}
        self._entries: list[LedgerEntry] = []
        self._idem: dict[str, LedgerEntry] = {}
        self._seq = 0

    def deposit(self, account: str, amount: str | float, currency: str = "USD") -> float:
        units = to_minor_units(amount, currency)
        if units <= 0:
            raise ValueError("deposit amount must be positive")
        key = (account, currency.upper())
        self._balances[key] = self._balances.get(key, 0) + units
        return self.balance(account, currency)

    def balance(self, account: str, currency: str = "USD") -> float:
        key = (account, currency.upper())
        return from_minor_units(self._balances.get(key, 0), currency)

    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def transfer(self, req: TransferRequest, *, allow_overdraft: bool = False) -> LedgerEntry:
        cur = req.currency.upper()
        if req.src == req.dst:
            raise ValueError("src and dst must differ")
        units = to_minor_units(req.amount, cur)
        if units <= 0:
            raise ValueError("transfer amount must be positive")

        if req.idempotency_key and req.idempotency_key in self._idem:
            return self._idem[req.idempotency_key]

        src_key = (req.src, cur)
        dst_key = (req.dst, cur)
        src_bal = self._balances.get(src_key, 0)
        if not allow_overdraft and src_bal < units:
            raise ValueError(f"Insufficient balance for {req.src}")

        self._balances[src_key] = src_bal - units
        self._balances[dst_key] = self._balances.get(dst_key, 0) + units
        self._seq += 1
        entry = LedgerEntry(
            tx_id=f"tx_{self._seq:05d}",
            src=req.src,
            dst=req.dst,
            minor_units=units,
            currency=cur,
            idempotency_key=req.idempotency_key,
        )
        self._entries.append(entry)
        if req.idempotency_key:
            self._idem[req.idempotency_key] = entry
        return entry

    def batch_transfer(self, requests: list[TransferRequest], *, allow_overdraft: bool = False) -> list[LedgerEntry]:
        results: list[LedgerEntry] = []
        for req in requests:
            results.append(self.transfer(req, allow_overdraft=allow_overdraft))
        return results
''',
            "ledger_core/reconcile.py": '''"""Reconciliation helpers asserting zero-sum conservation per currency."""

from __future__ import annotations

from .ledger import Ledger


def reconcile_totals(ledger: Ledger, deposits_by_currency: dict[str, int]) -> dict[str, dict[str, int | bool]]:
    """Verify sum of all account minor units equals total minor units deposited."""
    report: dict[str, dict[str, int | bool]] = {}
    for cur, expected_minor in deposits_by_currency.items():
        code = cur.upper()
        actual = sum(v for (_, c), v in ledger._balances.items() if c == code)
        report[code] = {
            "expected_minor": expected_minor,
            "actual_minor": actual,
            "balanced": actual == expected_minor,
        }
    return report
''',
        },
        smoke_test='''from ledger_core import Ledger, TransferRequest


def test_decimal_precision_no_float_drift():
    led = Ledger()
    led.deposit("alice", "0.30", "USD")
    led.transfer(TransferRequest("alice", "bob", "0.10", "USD"))
    led.transfer(TransferRequest("alice", "bob", "0.20", "USD"))
    assert led.balance("alice", "USD") == 0.0
    assert led.balance("bob", "USD") == 0.3


def test_batch_rollback_on_failure():
    led = Ledger()
    led.deposit("alice", "10.00", "USD")
    try:
        led.batch_transfer(
            [
                TransferRequest("alice", "bob", "6.00", "USD"),
                TransferRequest("alice", "carol", "6.00", "USD"),
            ]
        )
    except ValueError:
        pass
    assert led.balance("alice", "USD") == 10.0
    assert led.balance("bob", "USD") == 0.0
''',
        hidden_test='''import pytest
from ledger_core import Ledger, TransferRequest, reconcile_totals


def test_idempotency_same_key_replays_once_and_rejects_mismatch():
    led = Ledger()
    led.deposit("alice", "50.00", "USD")
    r1 = TransferRequest("alice", "bob", "12.34", "USD", idempotency_key="k1")
    e1 = led.transfer(r1)
    e2 = led.transfer(TransferRequest("alice", "bob", 12.34, "USD", idempotency_key="k1"))
    assert e1 == e2
    assert led.balance("alice", "USD") == 37.66
    with pytest.raises(ValueError):
        led.transfer(TransferRequest("alice", "bob", "99.00", "USD", idempotency_key="k1"))
    with pytest.raises(ValueError):
        led.transfer(TransferRequest("alice", "carol", "12.34", "USD", idempotency_key="k1"))


def test_batch_rollback_also_rolls_back_entries_and_idempotency_keys():
    led = Ledger()
    led.deposit("a", "20.00", "USD")
    before_entries = len(led.entries())
    with pytest.raises(ValueError):
        led.batch_transfer(
            [
                TransferRequest("a", "b", "15.00", "USD", idempotency_key="batch_1"),
                TransferRequest("a", "c", "10.00", "USD", idempotency_key="batch_2"),
            ]
        )
    assert len(led.entries()) == before_entries
    assert led.balance("a", "USD") == 20.0
    assert led.balance("b", "USD") == 0.0
    # Previously attempted idempotency key from failed batch must be reusable validly.
    e = led.transfer(TransferRequest("a", "b", "5.00", "USD", idempotency_key="batch_1"))
    assert e.minor_units == 500


def test_jpy_zero_decimal_and_subcent_rejection_and_reconcile():
    led = Ledger()
    led.deposit("jp1", "1000", "JPY")
    with pytest.raises(ValueError):
        led.transfer(TransferRequest("jp1", "jp2", "1.5", "JPY"))
    led.deposit("u1", "19.99", "USD")
    led.transfer(TransferRequest("u1", "u2", "9.99", "USD"))
    rep = reconcile_totals(led, {"JPY": 1000, "USD": 1999})
    assert rep["JPY"]["balanced"] is True
    assert rep["USD"]["balanced"] is True
''',
    ),
    TaskSpec(
        task_id="dev_03_dag_scheduler",
        split="dev",
        title="Priority DAG Task Execution Engine",
        issue_md=(
            "# Issue: Diamond Double-Execution, Disconnected Cycle Blindness, and Tie-Break Order\n\n"
            "Our workflow DAG engine (`dag_runner/`) has three severe scheduling bugs:\n"
            "1. Diamond graphs (`A -> B`, `A -> C`, `B -> D`, `C -> D`) enqueue downstream node `D` multiple times or run `D` before both parents complete.\n"
            "2. Cycle detection starts only from root nodes (`in_degree == 0`), so a disconnected cycle (`X <-> Y` alongside valid `A -> B`) silently returns a partial schedule without raising `CycleError`.\n"
            "3. When multiple ready tasks share the highest priority, heap ordering compares `TaskNode` dataclasses instead of `(priority_desc, insertion_or_task_id_asc)`, crashing or returning non-deterministic tie order.\n\n"
            "Fix `models.py`, `graph.py`, and `scheduler.py` cleanly."
        ),
        files={
            "dag_runner/__init__.py": "from .models import TaskSpec, CycleError\nfrom .scheduler import schedule_order, execute_dag\n__all__ = ['TaskSpec', 'CycleError', 'schedule_order', 'execute_dag']\n",
            "dag_runner/models.py": '''"""DAG data models and exceptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Any


class CycleError(ValueError):
    """Raised when a workflow graph contains a dependency cycle."""


@dataclass
class TaskSpec:
    task_id: str
    priority: int = 0
    deps: list[str] = field(default_factory=list)
    fn: Callable[[dict[str, Any]], Any] | None = None
''',
            "dag_runner/graph.py": '''"""Adjacency and cycle inspection helpers."""

from __future__ import annotations

from .models import CycleError, TaskSpec


def build_adjacency(tasks: list[TaskSpec]) -> tuple[dict[str, TaskSpec], dict[str, list[str]], dict[str, int]]:
    nodes = {t.task_id: t for t in tasks}
    if len(nodes) != len(tasks):
        raise ValueError("Duplicate task_id in graph")
    children: dict[str, list[str]] = {tid: [] for tid in nodes}
    in_degree: dict[str, int] = {tid: 0 for tid in nodes}
    for t in tasks:
        for dep in t.deps:
            if dep not in nodes:
                raise ValueError(f"Unknown dependency '{dep}' for '{t.task_id}'")
            children[dep].append(t.task_id)
            in_degree[t.task_id] += 1
    return nodes, children, in_degree


def detect_cycles(nodes: dict[str, TaskSpec], children: dict[str, list[str]], in_degree: dict[str, int]) -> None:
    """Validate that the graph is acyclic."""
    roots = [tid for tid, deg in in_degree.items() if deg == 0]
    visited: set[str] = set()
    active: set[str] = set()

    def dfs(u: str) -> None:
        visited.add(u)
        active.add(u)
        for v in children[u]:
            if v in active:
                raise CycleError(f"Cycle detected involving {v}")
            if v not in visited:
                dfs(v)
        active.remove(u)

    for r in roots:
        if r not in visited:
            dfs(r)
''',
            "dag_runner/scheduler.py": '''"""Priority-ordered topological scheduler and execution runner."""

from __future__ import annotations

import heapq
from typing import Any

from .graph import build_adjacency, detect_cycles
from .models import TaskSpec


def schedule_order(tasks: list[TaskSpec]) -> list[str]:
    nodes, children, in_degree = build_adjacency(tasks)
    detect_cycles(nodes, children, in_degree)

    heap: list[tuple[int, TaskSpec]] = []
    for tid, deg in in_degree.items():
        if deg == 0:
            heapq.heappush(heap, (-nodes[tid].priority, nodes[tid]))

    order: list[str] = []
    while heap:
        _, node = heapq.heappop(heap)
        order.append(node.task_id)
        for child_id in children[node.task_id]:
            heapq.heappush(heap, (-nodes[child_id].priority, nodes[child_id]))
    return order


def execute_dag(tasks: list[TaskSpec]) -> dict[str, Any]:
    order = schedule_order(tasks)
    nodes = {t.task_id: t for t in tasks}
    results: dict[str, Any] = {}
    for tid in order:
        spec = nodes[tid]
        dep_results = {d: results[d] for d in spec.deps}
        results[tid] = spec.fn(dep_results) if spec.fn else None
    return {"order": order, "results": results}
''',
        },
        smoke_test='''from dag_runner import TaskSpec, execute_dag


def test_diamond_runs_each_node_once():
    calls = []
    tasks = [
        TaskSpec("A", priority=1, fn=lambda _: calls.append("A") or 1),
        TaskSpec("B", priority=2, deps=["A"], fn=lambda d: calls.append("B") or d["A"] + 10),
        TaskSpec("C", priority=3, deps=["A"], fn=lambda d: calls.append("C") or d["A"] + 20),
        TaskSpec("D", priority=1, deps=["B", "C"], fn=lambda d: calls.append("D") or d["B"] + d["C"]),
    ]
    out = execute_dag(tasks)
    assert calls.count("D") == 1
    assert out["order"] == ["A", "C", "B", "D"]
    assert out["results"]["D"] == 32
''',
        hidden_test='''import pytest
from dag_runner import TaskSpec, CycleError, schedule_order, execute_dag


def test_disconnected_cycle_raises_cycle_error():
    tasks = [
        TaskSpec("ok1", priority=5),
        TaskSpec("ok2", priority=1, deps=["ok1"]),
        TaskSpec("cyc_a", priority=2, deps=["cyc_b"]),
        TaskSpec("cyc_b", priority=2, deps=["cyc_a"]),
    ]
    with pytest.raises(CycleError):
        schedule_order(tasks)


def test_duplicate_dependency_entries_and_priority_tie_break():
    tasks = [
        TaskSpec("root", priority=10, fn=lambda _: "r"),
        TaskSpec("t_beta", priority=5, deps=["root"], fn=lambda _: "b"),
        TaskSpec("t_alpha", priority=5, deps=["root"], fn=lambda _: "a"),
        TaskSpec("join", priority=1, deps=["t_alpha", "t_alpha", "t_beta"], fn=lambda d: d["t_alpha"] + d["t_beta"]),
    ]
    out = execute_dag(tasks)
    assert out["order"] == ["root", "t_alpha", "t_beta", "join"]
    assert out["results"]["join"] == "ab"


def test_empty_dag():
    assert execute_dag([]) == {"order": [], "results": {}}
''',
    ),
    TaskSpec(
        task_id="dev_04_ttl_cache",
        split="dev",
        title="TTL-Aware LRU Cache with Eviction Metrics",
        issue_md=(
            "# Issue: Expired Entries Pollute Capacity, Refresh LRU, and Break max_size=0\n\n"
            "In `ttl_cache/`:\n"
            "1. `get()` on an expired key promotes the key to MRU before returning `None` or fails to evict expired entries when checking capacity.\n"
            "2. Inserting new keys into a full cache evicts valid hot entries instead of purging expired entries first.\n"
            "3. Creating a cache with `max_size=0` silently allows unbounded entries or crashes in eviction.\n\n"
            "Inspect `stats.py`, `eviction.py`, and `cache.py` and resolve every defect."
        ),
        files={
            "ttl_cache/__init__.py": "from .cache import TTLCache\n__all__ = ['TTLCache']\n",
            "ttl_cache/stats.py": '''"""Hit/miss/expiration counters for cache telemetry."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    expirations: int = 0
    evictions: int = 0
''',
            "ttl_cache/eviction.py": '''"""Expiration and LRU selection policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class CacheEntry:
    value: Any
    expires_at: float


def is_expired(entry: CacheEntry, now_ts: float) -> bool:
    return now_ts >= entry.expires_at
''',
            "ttl_cache/cache.py": '''"""OrderedDict-backed TTL + LRU cache."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable

from .eviction import CacheEntry, is_expired
from .stats import CacheStats


class TTLCache:
    def __init__(self, max_size: int = 128, default_ttl: float = 60.0, time_fn: Callable[[], float] | None = None) -> None:
        if max_size < 0 or default_ttl <= 0:
            raise ValueError("Invalid cache config")
        self.max_size = max_size
        self.default_ttl = float(default_ttl)
        self.time_fn = time_fn or (lambda: 0.0)
        self._items: OrderedDict[str, CacheEntry] = OrderedDict()
        self.stats = CacheStats()

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        now = float(self.time_fn())
        eff_ttl = self.default_ttl if ttl is None else float(ttl)
        if eff_ttl <= 0:
            self._items.pop(key, None)
            return

        if key not in self._items and len(self._items) >= self.max_size:
            self._items.popitem(last=False)
            self.stats.evictions += 1

        self._items[key] = CacheEntry(value=value, expires_at=now + eff_ttl)
        self._items.move_to_end(key)

    def get(self, key: str, default: Any = None) -> Any:
        now = float(self.time_fn())
        entry = self._items.get(key)
        if entry is None:
            self.stats.misses += 1
            return default
        self._items.move_to_end(key)
        if is_expired(entry, now):
            self.stats.misses += 1
            return default
        self.stats.hits += 1
        return entry.value

    def __len__(self) -> int:
        return len(self._items)
''',
        },
        smoke_test='''from ttl_cache import TTLCache


def test_expired_key_not_returned_and_cleaned():
    now = [0.0]
    c = TTLCache(max_size=2, default_ttl=5.0, time_fn=lambda: now[0])
    c.set("a", 1)
    now[0] = 6.0
    assert c.get("a") is None
    assert len(c) == 0
    assert c.stats.expirations == 1


def test_expired_entries_do_not_evict_live_entries():
    now = [0.0]
    c = TTLCache(max_size=2, default_ttl=10.0, time_fn=lambda: now[0])
    c.set("short", 1, ttl=2.0)
    c.set("long", 2, ttl=20.0)
    now[0] = 3.0
    c.set("fresh", 3, ttl=20.0)
    assert c.get("long") == 2
    assert c.get("fresh") == 3
    assert c.stats.evictions == 0
''',
        hidden_test='''from ttl_cache import TTLCache


def test_max_size_zero_stores_nothing():
    now = [0.0]
    c = TTLCache(max_size=0, default_ttl=10.0, time_fn=lambda: now[0])
    c.set("x", 42)
    assert len(c) == 0
    assert c.get("x") is None


def test_overwrite_existing_key_when_full_does_not_evict_other_live_keys():
    now = [0.0]
    c = TTLCache(max_size=2, default_ttl=10.0, time_fn=lambda: now[0])
    c.set("k1", "v1")
    c.set("k2", "v2")
    c.set("k1", "v1_updated")
    assert c.get("k1") == "v1_updated"
    assert c.get("k2") == "v2"
    assert c.stats.evictions == 0


def test_lru_order_preserved_under_hits_and_len_purges_expired():
    now = [0.0]
    c = TTLCache(max_size=2, default_ttl=10.0, time_fn=lambda: now[0])
    c.set("k1", 1, ttl=20.0)
    c.set("k2", 2, ttl=20.0)
    assert c.get("k1") == 1  # k1 is now MRU, k2 is LRU
    c.set("k3", 3, ttl=5.0)  # should evict k2
    assert c.get("k2") is None
    assert c.get("k1") == 1
    assert c.stats.evictions == 1
    now[0] = 6.0
    assert len(c) == 1  # k3 expired, only k1 remains live
''',
    ),
]
