"""Dev tasks 5-8: webhook guard, semver resolver, SLA window, fencing lease lock."""

from __future__ import annotations

from relaybench.tasks import TaskSpec

TASKS_DEV_PART2: list[TaskSpec] = [
    TaskSpec(
        task_id="dev_05_webhook_guard",
        split="dev",
        title="Webhook HMAC & Replay Protection Guard",
        issue_md=(
            "# Issue: Signature Encoding Normalization, Clock-Skew Replay Bypass, and Cache Prune Bug\n\n"
            "In `webhook_guard/`:\n"
            "1. Signature verification compares hex digests with `==`, rejects uppercase `SHA256=...` prefixes, and signs timestamp+body inconsistently with whitespace differences.\n"
            "2. Requests with timestamps far in the *future* (`ts - now > max_skew`) pass the age check because `now - ts <= max_skew` is only one-sided!\n"
            "3. Replay cache stores `(ts, nonce)` but forgets to include `ts` cleanup properly when evicted early or checked across repeated identical nonces from different timestamps.\n\n"
            "Fix `signer.py`, `replay.py`, and `verifier.py`."
        ),
        files={
            "webhook_guard/__init__.py": "from .signer import compute_signature\nfrom .verifier import WebhookVerifier\n__all__ = ['compute_signature', 'WebhookVerifier']\n",
            "webhook_guard/signer.py": '''"""HMAC-SHA256 payload signing and canonical header parsing."""

from __future__ import annotations

import hashlib
import hmac


def compute_signature(secret: bytes, timestamp: int, payload: bytes) -> str:
    msg = f"{timestamp}.".encode("utf-8") + payload
    digest = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def parse_signature_header(header: str) -> str | None:
    if not header or "=" not in header:
        return None
    algo, sig = header.split("=", 1)
    if algo != "sha256":
        return None
    return sig
''',
            "webhook_guard/replay.py": '''"""Bounded nonce replay detector with TTL expiration."""

from __future__ import annotations


class ReplayCache:
    def __init__(self, ttl_seconds: int = 300) -> None:
        self.ttl = int(ttl_seconds)
        self._seen: dict[str, int] = {}

    def prune(self, now_ts: int) -> None:
        cutoff = now_ts - self.ttl
        stale = [k for k, ts in self._seen.items() if ts <= cutoff]
        for k in stale:
            del self._seen[k]

    def check_and_mark(self, nonce: str, now_ts: int) -> bool:
        """Return True if nonce is fresh and recorded; False if replayed."""
        self.prune(now_ts)
        if nonce in self._seen:
            return False
        self._seen[nonce] = now_ts
        return True
''',
            "webhook_guard/verifier.py": '''"""End-to-end webhook authenticity and replay verifier."""

from __future__ import annotations

from dataclasses import dataclass

from .replay import ReplayCache
from .signer import compute_signature, parse_signature_header


@dataclass(frozen=True)
class VerifyResult:
    valid: bool
    reason: str


class WebhookVerifier:
    def __init__(self, secret: bytes, *, max_skew_seconds: int = 300, replay_ttl: int = 300) -> None:
        self.secret = secret
        self.max_skew = int(max_skew_seconds)
        self.replay = ReplayCache(ttl_seconds=replay_ttl)

    def verify(self, *, timestamp: int, nonce: str, payload: bytes, signature_header: str, now_ts: int) -> VerifyResult:
        if now_ts - timestamp > self.max_skew:
            return VerifyResult(False, "timestamp_too_old")

        parsed = parse_signature_header(signature_header)
        if parsed is None:
            return VerifyResult(False, "malformed_signature")

        expected = compute_signature(self.secret, timestamp, payload).split("=", 1)[1]
        if parsed != expected:
            return VerifyResult(False, "invalid_signature")

        if not self.replay.check_and_mark(nonce, timestamp):
            return VerifyResult(False, "replay_detected")

        return VerifyResult(True, "ok")
''',
        },
        smoke_test='''from webhook_guard import WebhookVerifier, compute_signature


def test_valid_and_replay_rejected():
    v = WebhookVerifier(b"topsecret", max_skew_seconds=60, replay_ttl=120)
    sig = compute_signature(b"topsecret", 1000, b'{"ok":true}').upper()
    r1 = v.verify(timestamp=1000, nonce="n1", payload=b'{"ok":true}', signature_header=sig, now_ts=1005)
    assert r1.valid is True
    r2 = v.verify(timestamp=1000, nonce="n1", payload=b'{"ok":true}', signature_header=sig, now_ts=1006)
    assert r2.valid is False
    assert r2.reason == "replay_detected"
''',
        hidden_test='''from webhook_guard import WebhookVerifier, compute_signature


def test_future_timestamp_skew_rejected():
    v = WebhookVerifier(b"s3cr3t", max_skew_seconds=60, replay_ttl=120)
    sig = compute_signature(b"s3cr3t", 5000, b"data")
    res = v.verify(timestamp=5000, nonce="f1", payload=b"data", signature_header=sig, now_ts=1000)
    assert res.valid is False
    assert "skew" in res.reason or "future" in res.reason


def test_case_insensitive_prefix_and_digest_and_replay_ttl_uses_now_ts():
    v = WebhookVerifier(b"k", max_skew_seconds=60, replay_ttl=120)
    sig_upper = compute_signature(b"k", 1000, b"abc").upper()
    assert v.verify(timestamp=1000, nonce="n2", payload=b"abc", signature_header=sig_upper, now_ts=1050).valid is True
    # Replaying with timestamp=1050 at now_ts=1110 should still be caught because TTL is relative to arrival/recording time (1050 -> expires after 1170), not event timestamp 1000!
    sig2 = compute_signature(b"k", 1050, b"abc")
    res = v.verify(timestamp=1050, nonce="n2", payload=b"abc", signature_header=sig2, now_ts=1125)
    assert res.valid is False
    assert res.reason == "replay_detected"


def test_failed_signature_does_not_burn_nonce():
    v = WebhookVerifier(b"k", max_skew_seconds=60)
    bad = v.verify(timestamp=1000, nonce="n3", payload=b"abc", signature_header="sha256=deadbeef", now_ts=1001)
    assert bad.valid is False
    good_sig = compute_signature(b"k", 1000, b"abc")
    ok = v.verify(timestamp=1000, nonce="n3", payload=b"abc", signature_header=good_sig, now_ts=1002)
    assert ok.valid is True
''',
    ),
    TaskSpec(
        task_id="dev_06_semver_resolver",
        split="dev",
        title="SemVer Constraint Solver",
        issue_md=(
            "# Issue: Pre-Release Lexical Ordering, ^0.0.x Range Leak, and Exclusion Priority\n\n"
            "In `semver_solver/`:\n"
            "1. Pre-release identifiers are compared lexicographically (`'10' < '2'`) instead of SemVer numeric-vs-alphanumeric comparison (`alpha.2 < alpha.10`), and build metadata (`+build1`) incorrectly affects equality/ordering.\n"
            "2. Caret range `^0.0.3` erroneously allows `0.0.4` instead of pinning `<0.0.4` (for `^0.0.x`, patch must stay pinned; for `^0.x.y`, minor stays pinned).\n"
            "3. Selecting the highest satisfying version mistakenly picks pre-release versions (`2.0.0-rc.1`) for `>=1.0.0` ranges even when no constraint opts into that major.minor.patch pre-release.\n\n"
            "Fix `version.py`, `range_spec.py`, and `resolver.py`."
        ),
        files={
            "semver_solver/__init__.py": "from .version import SemVer\nfrom .resolver import resolve_highest\n__all__ = ['SemVer', 'resolve_highest']\n",
            "semver_solver/version.py": r'''"""SemVer 2.0.0 parser and comparator."""

from __future__ import annotations

import re
from dataclasses import dataclass

_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$")


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: str = ""

    @classmethod
    def parse(cls, raw: str) -> "SemVer":
        m = _RE.match(raw.strip())
        if not m:
            raise ValueError(f"Invalid SemVer: {raw}")
        pre = tuple(m.group(4).split(".")) if m.group(4) else ()
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)), pre, m.group(5) or "")

    def _cmp_key(self) -> tuple:
        # Bug: stable vs prerelease & numeric pre-release identifiers & build equality.
        return (self.major, self.minor, self.patch, 0 if self.prerelease else 1, self.prerelease, self.build)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._cmp_key() < other._cmp_key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._cmp_key() == other._cmp_key()

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            base += "-" + ".".join(self.prerelease)
        return base
''',
            "semver_solver/range_spec.py": '''"""Constraint parsing (^, ~, >=, <, ==, <=, >)."""

from __future__ import annotations

from .version import SemVer


def _match_single(ver: SemVer, token: str) -> bool:
    if token.startswith("^"):
        base = SemVer.parse(token[1:])
        if base.major > 0:
            upper = SemVer(base.major + 1, 0, 0)
        else:
            upper = SemVer(0, base.minor + 1, 0)
        return base <= ver < upper

    if token.startswith("~"):
        base = SemVer.parse(token[1:])
        upper = SemVer(base.major, base.minor + 1, 0)
        return base <= ver < upper

    for op in (">=", "<=", "==", ">", "<"):
        if token.startswith(op):
            rhs = SemVer.parse(token[len(op) :])
            if op == ">=":
                return ver >= rhs
            if op == "<=":
                return ver <= rhs
            if op == "==":
                return ver == rhs
            if op == ">":
                return ver > rhs
            if op == "<":
                return ver < rhs

    rhs = SemVer.parse(token)
    return ver == rhs


def satisfies(ver: SemVer, spec: str) -> bool:
    tokens = [tok.strip() for tok in spec.replace(",", " ").split() if tok.strip()]
    return all(_match_single(ver, tok) for tok in tokens)
''',
            "semver_solver/resolver.py": '''"""Dependency candidate selection."""

from __future__ import annotations

from .range_spec import satisfies
from .version import SemVer


def resolve_highest(available: list[str], spec: str) -> str | None:
    versions = [SemVer.parse(v) for v in available]
    matching = [v for v in versions if satisfies(v, spec)]
    if not matching:
        return None
    best = max(matching)
    return str(best)
''',
        },
        smoke_test='''from semver_solver import SemVer, resolve_highest


def test_prerelease_numeric_and_build_ignored():
    assert SemVer.parse("1.0.0-alpha.2") < SemVer.parse("1.0.0-alpha.10")
    assert SemVer.parse("1.0.0+exp.sha.1") == SemVer.parse("1.0.0+exp.sha.2")


def test_caret_zero_zero_x():
    got = resolve_highest(["0.0.2", "0.0.3", "0.0.4", "0.1.0"], "^0.0.3")
    assert got == "0.0.3"
''',
        hidden_test='''from semver_solver import SemVer, resolve_highest


def test_prerelease_not_implicitly_matched_unless_same_tuple_in_spec():
    candidates = ["1.2.0", "1.3.0-alpha.1", "1.3.0-rc.2", "2.0.0-alpha.1"]
    assert resolve_highest(candidates, ">=1.0.0 <2.0.0") == "1.2.0"
    assert resolve_highest(candidates, ">=1.3.0-alpha.1 <2.0.0") == "1.3.0-rc.2"


def test_numeric_vs_string_prerelease_identifier_rules():
    # SemVer 2.0.0 section 11.4.3: numeric identifiers always have lower precedence than non-numeric.
    assert SemVer.parse("1.0.0-1") < SemVer.parse("1.0.0-alpha")
    assert SemVer.parse("1.0.0-alpha") < SemVer.parse("1.0.0-alpha.1")
    assert SemVer.parse("1.0.0-beta.2") < SemVer.parse("1.0.0-beta.10")


def test_caret_prerelease_and_tilde_boundaries():
    pool = ["0.2.3", "0.2.9", "0.3.0-alpha.1", "0.3.0"]
    assert resolve_highest(pool, "^0.2.3") == "0.2.9"
    assert resolve_highest(["1.2.3", "1.2.9", "1.3.0"], "~1.2.3") == "1.2.9"
''',
    ),
    TaskSpec(
        task_id="dev_07_sla_window",
        split="dev",
        title="Sliding-Window SLA Percentile & Alert Engine",
        issue_md=(
            "# Issue: Stale Ring-Buffer Buckets, Nearest-Rank P95 Off-By-One, and Hysteresis Bug\n\n"
            "In `sla_monitor/`:\n"
            "1. When no samples arrive for longer than `window_seconds`, `buckets.py` wraps around without resetting skipped slots, leaking old counts into the current window.\n"
            "2. `percentile(samples, 95)` in `aggregator.py` miscalculates nearest-rank indices for small arrays (`math.floor` vs `math.ceil(p/100 * n) - 1`).\n"
            "3. `alerts.py` resets healthy recovery count only partially and triggers flapping immediately on a single brief dip even when `recover_streak=2` is configured.\n\n"
            "Fix `buckets.py`, `aggregator.py`, and `alerts.py`."
        ),
        files={
            "sla_monitor/__init__.py": "from .aggregator import SLAWindow\nfrom .alerts import AlertStateMachine\n__all__ = ['SLAWindow', 'AlertStateMachine']\n",
            "sla_monitor/buckets.py": '''"""Fixed-width ring buffer buckets indexed by second."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SecondBucket:
    ts: int = -1
    latencies: list[float] = field(default_factory=list)
    errors: int = 0
    total: int = 0


class RingBuckets:
    def __init__(self, window_seconds: int) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.window_seconds = int(window_seconds)
        self.slots = [SecondBucket() for _ in range(self.window_seconds)]

    def record(self, ts_sec: int, latency_ms: float, *, error: bool = False) -> None:
        idx = ts_sec % self.window_seconds
        slot = self.slots[idx]
        if slot.ts != ts_sec:
            slot.ts = ts_sec
            slot.latencies.clear()
            slot.errors = 0
            slot.total = 0
        slot.latencies.append(float(latency_ms))
        slot.total += 1
        if error:
            slot.errors += 1

    def active_buckets(self, now_sec: int) -> list[SecondBucket]:
        cutoff = now_sec - self.window_seconds
        return [s for s in self.slots if s.ts >= cutoff]
''',
            "sla_monitor/aggregator.py": '''"""Windowed latency percentile and error-rate aggregator."""

from __future__ import annotations

import math

from .buckets import RingBuckets


def nearest_rank_percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = int(math.floor((pct / 100.0) * len(ordered)))
    idx = min(len(ordered) - 1, max(0, rank))
    return ordered[idx]


class SLAWindow:
    def __init__(self, window_seconds: int = 60) -> None:
        self.buckets = RingBuckets(window_seconds)

    def add(self, ts_sec: int, latency_ms: float, *, error: bool = False) -> None:
        self.buckets.record(ts_sec, latency_ms, error=error)

    def summary(self, now_sec: int) -> dict[str, float | int]:
        active = self.buckets.active_buckets(now_sec)
        latencies: list[float] = []
        total = 0
        errors = 0
        for b in active:
            latencies.extend(b.latencies)
            total += b.total
            errors += b.errors
        err_rate = (errors / total) if total else 0.0
        return {
            "count": total,
            "errors": errors,
            "error_rate": round(err_rate, 6),
            "p95_ms": nearest_rank_percentile(latencies, 95.0),
        }
''',
            "sla_monitor/alerts.py": '''"""Alert hysteresis state machine (breach streak vs recovery streak)."""

from __future__ import annotations


class AlertStateMachine:
    def __init__(self, threshold_p95_ms: float, *, breach_streak: int = 2, recover_streak: int = 2) -> None:
        self.threshold = float(threshold_p95_ms)
        self.breach_streak = int(breach_streak)
        self.recover_streak = int(recover_streak)
        self.firing = False
        self._breaches = 0
        self._recoveries = 0

    def update(self, p95_ms: float) -> bool:
        if p95_ms > self.threshold:
            self._breaches += 1
            if self._breaches >= self.breach_streak:
                self.firing = True
        else:
            self._breaches = 0
            if self.firing:
                self._recoveries += 1
                if self._recoveries >= self.recover_streak:
                    self.firing = False
                    self._recoveries = 0
        return self.firing
''',
        },
        smoke_test='''from sla_monitor import SLAWindow, AlertStateMachine


def test_window_expiration_and_p95():
    win = SLAWindow(window_seconds=10)
    win.add(0, 500.0, error=True)
    # At now_sec=10, window covers [1..10], so t=0 must be excluded (window width 10)!
    rep = win.summary(10)
    assert rep["count"] == 0
    for i in range(1, 21):
        win.add(10, float(i * 10))
    assert win.summary(10)["p95_ms"] == 190.0


def test_alert_hysteresis():
    sm = AlertStateMachine(200.0, breach_streak=2, recover_streak=2)
    assert sm.update(250.0) is False
    assert sm.update(250.0) is True
    assert sm.update(100.0) is True
    assert sm.update(100.0) is False
''',
        hidden_test='''from sla_monitor import SLAWindow, AlertStateMachine


def test_recovery_streak_resets_when_breach_interrupts_recovery():
    sm = AlertStateMachine(100.0, breach_streak=2, recover_streak=2)
    sm.update(150.0)
    assert sm.update(150.0) is True
    assert sm.update(50.0) is True  # 1 recovery
    assert sm.update(150.0) is True  # interruption must reset recovery counter!
    assert sm.update(50.0) is True  # only 1st recovery after interruption -> must STAY firing
    assert sm.update(50.0) is False  # 2nd consecutive healthy -> clears


def test_idle_gap_and_boundary_window_width_exact():
    win = SLAWindow(window_seconds=5)
    win.add(10, 100.0)
    win.add(14, 200.0)
    assert win.summary(14)["count"] == 2  # inclusive window [10, 11, 12, 13, 14] = 5s
    assert win.summary(15)["count"] == 1  # window [11..15] drops t=10
    win.add(100, 50.0)
    s = win.summary(100)
    assert s["count"] == 1
    assert s["p95_ms"] == 50.0
''',
    ),
    TaskSpec(
        task_id="dev_08_lease_lock",
        split="dev",
        title="Distributed Fencing-Token Lease Lock",
        issue_md=(
            "# Issue: Stale Fencing Tokens Accepted, Expiry Steal Race, and Namespace Prefix Collision\n\n"
            "In `lease_lock/`:\n"
            "1. Renewing a lease increments `epoch` or `fencing_token`, OR `validator.py` still accepts older fencing tokens once a resource changes owners.\n"
            "2. A client holding a lease that expired at `t == expires_at` can still validate operations or renew cleanly after another owner already acquired a higher fencing token.\n"
            "3. Resource lock prefixes (`db:prod` vs `db:prod_replica`) collide during `list_locks(prefix=...)` and cascading release.\n\n"
            "Fix `lease.py`, `registry.py`, and `validator.py`."
        ),
        files={
            "lease_lock/__init__.py": "from .registry import LeaseRegistry\nfrom .validator import OperationValidator\n__all__ = ['LeaseRegistry', 'OperationValidator']\n",
            "lease_lock/lease.py": '''"""Lease record model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Lease:
    resource: str
    owner: str
    fencing_token: int
    expires_at: float
''',
            "lease_lock/registry.py": '''"""Distributed lease manager with monotonically increasing fencing tokens."""

from __future__ import annotations

from .lease import Lease


class LeaseRegistry:
    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._counter = 0

    def acquire(self, resource: str, owner: str, now_ts: float, ttl: float) -> Lease | None:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        cur = self._leases.get(resource)
        if cur is not None and cur.expires_at > now_ts and cur.owner != owner:
            return None
        self._counter += 1
        lease = Lease(resource=resource, owner=owner, fencing_token=self._counter, expires_at=now_ts + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, owner: str, fencing_token: int, now_ts: float, ttl: float) -> Lease | None:
        cur = self._leases.get(resource)
        if cur is None or cur.owner != owner or cur.fencing_token != fencing_token:
            return None
        if cur.expires_at < now_ts:
            return None
        cur.expires_at = now_ts + ttl
        return cur

    def release(self, resource: str, owner: str, fencing_token: int) -> bool:
        cur = self._leases.get(resource)
        if cur and cur.owner == owner and cur.fencing_token == fencing_token:
            del self._leases[resource]
            return True
        return False

    def list_locks(self, prefix: str, now_ts: float) -> list[Lease]:
        return [l for r, l in self._leases.items() if r.startswith(prefix) and l.expires_at > now_ts]
''',
            "lease_lock/validator.py": '''"""Fencing-token storage guard rejecting zombie writers."""

from __future__ import annotations

from .lease import Lease


class OperationValidator:
    def __init__(self) -> None:
        self._highest_seen: dict[str, int] = {}

    def authorize_write(self, resource: str, fencing_token: int, now_ts: float, active_lease: Lease | None) -> bool:
        if active_lease is not None and active_lease.expires_at < now_ts:
            return False
        prev = self._highest_seen.get(resource, 0)
        if fencing_token < prev:
            return False
        self._highest_seen[resource] = fencing_token
        return True
''',
        },
        smoke_test='''from lease_lock import LeaseRegistry, OperationValidator


def test_fencing_token_blocks_stale_writer_after_takeover():
    reg = LeaseRegistry()
    val = OperationValidator()
    l1 = reg.acquire("db:main", "worker_a", now_ts=0.0, ttl=10.0)
    assert l1 is not None
    l2 = reg.acquire("db:main", "worker_b", now_ts=10.0, ttl=10.0)
    assert l2 is not None and l2.fencing_token > l1.fencing_token
    assert val.authorize_write("db:main", l1.fencing_token, now_ts=11.0, active_lease=l2) is False
    assert val.authorize_write("db:main", l2.fencing_token, now_ts=11.0, active_lease=l2) is True
''',
        hidden_test='''from lease_lock import LeaseRegistry, OperationValidator


def test_expired_lease_at_exact_boundary_cannot_renew_or_write():
    reg = LeaseRegistry()
    val = OperationValidator()
    l1 = reg.acquire("svc:alpha", "w1", now_ts=0.0, ttl=10.0)
    assert l1 is not None
    # Exactly at expires_at (now_ts == 10.0), lease is EXPIRED!
    assert reg.renew("svc:alpha", "w1", l1.fencing_token, now_ts=10.0, ttl=10.0) is None
    assert val.authorize_write("svc:alpha", l1.fencing_token, now_ts=10.0, active_lease=l1) is False


def test_authorize_rejects_mismatched_active_lease_even_without_prior_write():
    reg = LeaseRegistry()
    val = OperationValidator()
    l1 = reg.acquire("db:x", "w1", now_ts=0.0, ttl=5.0)
    l2 = reg.acquire("db:x", "w2", now_ts=5.0, ttl=10.0)
    # w1 never wrote before losing the lease, then tries zombie write with l1.fencing_token while l2 holds active_lease!
    assert val.authorize_write("db:x", l1.fencing_token, now_ts=6.0, active_lease=l2) is False
    assert val.authorize_write("db:x", l1.fencing_token, now_ts=6.0, active_lease=None) is False


def test_namespace_prefix_boundary_prevents_sibling_collision():
    reg = LeaseRegistry()
    reg.acquire("db:prod", "w1", now_ts=0.0, ttl=10.0)
    reg.acquire("db:prod_replica", "w2", now_ts=0.0, ttl=10.0)
    reg.acquire("db:prod:shard1", "w3", now_ts=0.0, ttl=10.0)
    matched = sorted(l.resource for l in reg.list_locks("db:prod", now_ts=1.0))
    assert matched == ["db:prod", "db:prod:shard1"]
''',
    ),
]
