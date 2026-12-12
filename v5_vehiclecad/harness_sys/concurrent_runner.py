"""Multi-Model x Multi-Task x Multi-Arm Concurrent Episode Scheduler with Atomic Resume.

Provides production-grade offline & live harness execution primitives:
  1. AtomicJsonlStore: Thread-safe atomic JSONL append (single serialized line + flush +
     os.fsync), exact deduplication by (episode_id, config_hash) for terminal `status=="ok"`
     records, and crash-safe truncated-tail recovery via temp-file + fsync + os.replace.
  2. ModelRateLimiter & TokenBucket: Per-model concurrency semaphores + token-bucket QPS
     limiters with exact peak-concurrency telemetry.
  3. RetryPolicy: Exponential backoff with full/equal jitter, explicit Retry-After header
     compliance on HTTP 429/5xx transient faults, and immediate fast-fail on 4xx client errors.
  4. ConcurrentEpisodeScheduler: Isolated per-episode work directories, per-episode
     wall-clock timeout circuit breaker, and zero-duplicate crash-resume execution.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time
from typing import Any, Callable, Iterator


# ---------------------------------------------------------------------------
# Typed Transient vs Non-Retryable Faults
# ---------------------------------------------------------------------------

class TransientRateLimitError(RuntimeError):
    """Simulated or real HTTP 429 rate-limit error with optional Retry-After (seconds)."""

    def __init__(
        self,
        message: str = "HTTP 429 Too Many Requests",
        *,
        status_code: int = 429,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s


class TransientServerError(RuntimeError):
    """Simulated or real HTTP 5xx transient gateway/backend error."""

    def __init__(
        self,
        message: str = "HTTP 503 Service Unavailable",
        *,
        status_code: int = 503,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s


class NonRetryableError(RuntimeError):
    """Non-retryable client/auth error (e.g. HTTP 400/401/403/404) that must fail fast."""

    def __init__(
        self,
        message: str = "HTTP 400 Bad Request",
        *,
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Deterministic Config Hashing & Episode Spec
# ---------------------------------------------------------------------------

def compute_config_hash(
    model_id: str,
    task_id: str,
    arm_id: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hex digest for (model, task, arm, harness params)."""
    canonical = json.dumps(
        {
            "model_id": str(model_id),
            "task_id": str(task_id),
            "arm_id": str(arm_id),
            "params": params or {},
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable specification of one isolated (model x task x arm) evaluation episode."""

    episode_id: str
    model_id: str
    task_id: str
    arm_id: str
    config_hash: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("episode_id must not be empty")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if not self.config_hash:
            object.__setattr__(
                self,
                "config_hash",
                compute_config_hash(self.model_id, self.task_id, self.arm_id, self.payload),
            )

    @property
    def key(self) -> tuple[str, str]:
        return (self.episode_id, self.config_hash)


# ---------------------------------------------------------------------------
# Atomic JSONL Store with Truncated-Tail Crash Recovery
# ---------------------------------------------------------------------------

@dataclass
class RecoveryResult:
    records: list[dict[str, Any]]
    completed_keys: set[tuple[str, str]]
    corrupted_lines_repaired: int
    valid_lines: int
    trailing_newline_repaired: bool = False


class AtomicJsonlStore:
    """Thread-safe JSONL ledger with fsync append and crash-safe truncated-tail recovery."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def _ensure_parent(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append_record(self, record: dict[str, Any]) -> None:
        """Atomically append one complete JSON line and fsync to disk."""
        line_str = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        if "\n" in line_str or "\r" in line_str:
            raise ValueError("Serialized JSON line must not contain raw newlines")
        line_bytes = (line_str + "\n").encode("utf-8")

        with self._lock:
            self._ensure_parent()
            with open(self.path, "ab") as fh:
                fh.write(line_bytes)
                fh.flush()
                os.fsync(fh.fileno())

    def recover_and_load(self) -> RecoveryResult:
        """Load valid records, repair any truncated/corrupted lines atomically, and build completed_keys.

        Only terminal `status == "ok"` records are added to `completed_keys` so failed,
        timed-out, or interrupted episodes are cleanly re-executed on resume.
        """
        with self._lock:
            if not self.path.exists():
                return RecoveryResult(
                    records=[],
                    completed_keys=set(),
                    corrupted_lines_repaired=0,
                    valid_lines=0,
                )

            raw_bytes = self.path.read_bytes()
            valid_records: list[dict[str, Any]] = []
            valid_raw_lines: list[bytes] = []
            corrupted = 0

            for raw_line in raw_bytes.splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    decoded = stripped.decode("utf-8")
                    obj = json.loads(decoded)
                    if not isinstance(obj, dict):
                        corrupted += 1
                        continue
                    valid_records.append(obj)
                    # Canonical single-line re-encoding guarantees clean newline termination
                    clean_line = (
                        json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
                    ).encode("utf-8")
                    valid_raw_lines.append(clean_line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    corrupted += 1

            missing_trailing_newline = bool(raw_bytes) and not raw_bytes.endswith(b"\n")
            if corrupted > 0 or missing_trailing_newline:
                self._atomic_rewrite(valid_raw_lines)

            completed: set[tuple[str, str]] = set()
            for rec in valid_records:
                if rec.get("status") == "ok":
                    ep_id = rec.get("episode_id")
                    cfg_h = rec.get("config_hash")
                    if isinstance(ep_id, str) and isinstance(cfg_h, str):
                        completed.add((ep_id, cfg_h))

            return RecoveryResult(
                records=valid_records,
                completed_keys=completed,
                corrupted_lines_repaired=corrupted,
                valid_lines=len(valid_records),
                trailing_newline_repaired=missing_trailing_newline,
            )

    def _atomic_rewrite(self, clean_lines: list[bytes]) -> None:
        """Write clean lines to a sibling temp file, fsync, and os.replace atomically."""
        self._ensure_parent()
        tmp_path = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp_path, "wb") as fh:
                for ln in clean_lines:
                    fh.write(ln)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def load_latest_by_key(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Return latest record per (episode_id, config_hash) after recovery."""
        rec = self.recover_and_load()
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for item in rec.records:
            ep_id = item.get("episode_id")
            cfg_h = item.get("config_hash")
            if isinstance(ep_id, str) and isinstance(cfg_h, str):
                latest[(ep_id, cfg_h)] = item
        return latest


# ---------------------------------------------------------------------------
# Per-Model Rate Limiter (Semaphore + Token Bucket) & Retry Policy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelLimitConfig:
    max_concurrency: int = 4
    requests_per_second: float = 10.0
    burst: int | None = None

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if self.requests_per_second <= 0:
            raise ValueError("requests_per_second must be > 0")
        if self.burst is not None and self.burst < 1:
            raise ValueError("burst must be >= 1")


class TokenBucket:
    """Thread-safe smooth token bucket rate limiter."""

    def __init__(self, rate_per_sec: float, capacity: float | None = None) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be > 0")
        self.rate = float(rate_per_sec)
        self.capacity = float(capacity if capacity is not None else max(1.0, rate_per_sec))
        self._tokens = self.capacity
        self._last_ts = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0, *, deadline: float | None = None) -> float:
        """Consume `tokens`, blocking smoothly if needed. Returns total wait time in seconds."""
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last_ts)
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
                self._last_ts = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                sleep_s = deficit / self.rate

            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("Deadline exceeded while waiting for rate-limiter token")
                sleep_s = min(sleep_s, rem)

            time.sleep(max(0.001, sleep_s))
            waited += max(0.001, sleep_s)


class ModelRateLimiter:
    """Per-model concurrency semaphore + token-bucket QPS limiter with peak tracking."""

    def __init__(
        self,
        model_limits: dict[str, ModelLimitConfig] | None = None,
        *,
        default_limit: ModelLimitConfig | None = None,
    ) -> None:
        self._default = default_limit or ModelLimitConfig()
        self._configs: dict[str, ModelLimitConfig] = dict(model_limits or {})
        self._lock = threading.Lock()
        self._semaphores: dict[str, threading.BoundedSemaphore] = {}
        self._buckets: dict[str, TokenBucket] = {}
        self._active: dict[str, int] = {}
        self._peak: dict[str, int] = {}
        self._acquired_count: dict[str, int] = {}

        for mid, cfg in self._configs.items():
            self._init_model(mid, cfg)

    def _init_model(self, model_id: str, cfg: ModelLimitConfig) -> None:
        self._semaphores[model_id] = threading.BoundedSemaphore(cfg.max_concurrency)
        cap = float(cfg.burst) if cfg.burst is not None else max(1.0, cfg.requests_per_second)
        self._buckets[model_id] = TokenBucket(cfg.requests_per_second, capacity=cap)
        self._active.setdefault(model_id, 0)
        self._peak.setdefault(model_id, 0)
        self._acquired_count.setdefault(model_id, 0)

    def _get_controls(self, model_id: str) -> tuple[threading.BoundedSemaphore, TokenBucket]:
        with self._lock:
            if model_id not in self._semaphores:
                cfg = self._configs.get(model_id, self._default)
                self._init_model(model_id, cfg)
            return self._semaphores[model_id], self._buckets[model_id]

    def get_config(self, model_id: str) -> ModelLimitConfig:
        return self._configs.get(model_id, self._default)

    @contextmanager
    def acquire(self, model_id: str, *, deadline: float | None = None) -> Iterator[None]:
        sem, bucket = self._get_controls(model_id)
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0 or not sem.acquire(timeout=rem):
                raise TimeoutError(f"Deadline exceeded acquiring concurrency slot for {model_id}")
        else:
            sem.acquire()

        entered = False
        try:
            bucket.acquire(1.0, deadline=deadline)
            with self._lock:
                self._active[model_id] = self._active.get(model_id, 0) + 1
                self._acquired_count[model_id] = self._acquired_count.get(model_id, 0) + 1
                if self._active[model_id] > self._peak.get(model_id, 0):
                    self._peak[model_id] = self._active[model_id]
                entered = True
            yield
        finally:
            if entered:
                with self._lock:
                    self._active[model_id] = max(0, self._active.get(model_id, 1) - 1)
            sem.release()

    @property
    def peak_concurrency_by_model(self) -> dict[str, int]:
        with self._lock:
            return dict(self._peak)

    @property
    def acquired_count_by_model(self) -> dict[str, int]:
        with self._lock:
            return dict(self._acquired_count)


@dataclass
class RetryPolicy:
    """Exponential backoff with jitter, Retry-After compliance, and 4xx fast-fail."""

    max_retries: int = 4
    base_delay_s: float = 0.05
    max_delay_s: float = 5.0
    jitter: str = "full"  # "full" or "equal"
    respect_retry_after: bool = True
    rng_seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.base_delay_s < 0 or self.max_delay_s < 0:
            raise ValueError("delays must be >= 0")
        if self.jitter not in ("full", "equal"):
            raise ValueError("jitter must be 'full' or 'equal'")
        self._rng = random.Random(self.rng_seed)
        self._rng_lock = threading.Lock()

    @staticmethod
    def extract_status_code(exc: BaseException) -> int | None:
        code = getattr(exc, "status_code", None)
        if isinstance(code, int):
            return code
        resp = getattr(exc, "response", None)
        if resp is not None and isinstance(getattr(resp, "status_code", None), int):
            return int(resp.status_code)
        return None

    @staticmethod
    def extract_retry_after_s(exc: BaseException) -> float | None:
        for attr in ("retry_after_s", "retry_after"):
            val = getattr(exc, attr, None)
            if val is not None:
                try:
                    fval = float(val)
                    if fval >= 0:
                        return fval
                except (TypeError, ValueError):
                    pass
        headers = getattr(exc, "headers", None)
        if headers is None and getattr(exc, "response", None) is not None:
            headers = getattr(exc.response, "headers", None)
        if isinstance(headers, dict):
            for k, v in headers.items():
                if str(k).lower() == "retry-after":
                    try:
                        fval = float(v)
                        if fval >= 0:
                            return fval
                    except (TypeError, ValueError):
                        pass
        return None

    def is_retryable(self, exc: BaseException) -> tuple[bool, float | None]:
        """Classify an exception as retryable (with optional Retry-After) or fast-fail."""
        if isinstance(exc, NonRetryableError):
            return False, None
        if isinstance(exc, (TransientRateLimitError, TransientServerError)):
            return True, self.extract_retry_after_s(exc)

        code = self.extract_status_code(exc)
        if code is not None:
            if code in (408, 429) or 500 <= code <= 599:
                return True, self.extract_retry_after_s(exc)
            if 400 <= code <= 499:
                return False, None

        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True, None
        return False, None

    def compute_backoff_s(
        self,
        attempt: int,
        *,
        retry_after_s: float | None = None,
    ) -> float:
        """Compute exponential backoff with jitter, honoring Retry-After when present."""
        exp_cap = min(self.max_delay_s, self.base_delay_s * (2 ** max(0, attempt)))
        with self._rng_lock:
            u = self._rng.random()
        if self.jitter == "equal":
            jittered = 0.5 * exp_cap + 0.5 * exp_cap * u
        else:
            jittered = exp_cap * u

        if self.respect_retry_after and retry_after_s is not None and retry_after_s > 0:
            return max(float(retry_after_s), jittered)
        return jittered


# ---------------------------------------------------------------------------
# Concurrent Episode Scheduler
# ---------------------------------------------------------------------------

def _safe_dirname(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "ep"


def _invoke_with_timeout(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    timeout_s: float,
    cancel_event: threading.Event,
) -> Any:
    """Execute `fn` in a daemon worker thread with cooperative wall-clock timeout release.

    Note: Python threads cannot be forcibly killed by the runtime; on timeout this signals
    `cancel_event` and releases the scheduler caller immediately. Hard termination of
    uncooperative compute jobs requires process/container isolation (e.g., subprocess/bwrap/docker).
    """
    box: dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["value"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    th.join(timeout=max(0.001, timeout_s))
    if th.is_alive():
        cancel_event.set()
        raise TimeoutError(f"Episode execution exceeded wall-clock timeout ({timeout_s:.3f}s)")
    if "error" in box:
        raise box["error"]
    return box.get("value")


@dataclass
class ScheduleRunSummary:
    total_specs: int
    skipped_completed: int
    executed: int
    succeeded: int
    failed: int
    timed_out: int
    total_retries: int
    total_backoff_s: float
    retry_after_respected_count: int
    corrupted_lines_repaired: int
    wall_time_s: float
    peak_concurrency_by_model: dict[str, int]
    records: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConcurrentEpisodeScheduler:
    """Multi-model x multi-task x multi-arm concurrent scheduler with atomic resume."""

    def __init__(
        self,
        store: AtomicJsonlStore,
        work_root: Path | str,
        *,
        rate_limiter: ModelRateLimiter | None = None,
        retry_policy: RetryPolicy | None = None,
        max_workers: int = 12,
    ) -> None:
        self.store = store
        self.work_root = Path(work_root)
        self.rate_limiter = rate_limiter or ModelRateLimiter()
        self.retry_policy = retry_policy or RetryPolicy()
        self.max_workers = max(1, int(max_workers))

    def _make_work_dir(self, spec: EpisodeSpec) -> Path:
        dirname = f"{_safe_dirname(spec.episode_id)}_{spec.config_hash[:12]}"
        wd = self.work_root / dirname
        wd.mkdir(parents=True, exist_ok=True)
        return wd

    def _execute_one(
        self,
        spec: EpisodeSpec,
        worker_fn: Callable[..., Any],
        accepts_cancel: bool,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        deadline = t0 + spec.timeout_s
        work_dir = self._make_work_dir(spec)
        cancel_event = threading.Event()

        attempts = 0
        retries = 0
        backoff_total_s = 0.0
        retry_after_respected = 0
        status = "failed"
        error_msg: str | None = None
        result_val: Any = None

        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                status = "timeout"
                error_msg = f"Episode wall-clock timeout ({spec.timeout_s:.3f}s) exhausted"
                break

            attempts += 1
            try:
                with self.rate_limiter.acquire(spec.model_id, deadline=deadline):
                    rem_exec = deadline - time.monotonic()
                    if rem_exec <= 0:
                        raise TimeoutError("Episode deadline expired prior to execution")
                    call_args = (spec, work_dir, cancel_event) if accepts_cancel else (spec, work_dir)
                    result_val = _invoke_with_timeout(worker_fn, call_args, rem_exec, cancel_event)
                status = "ok"
                error_msg = None
                break
            except TimeoutError as exc:
                status = "timeout"
                error_msg = str(exc)
                break
            except Exception as exc:  # noqa: BLE001
                retryable, retry_after_s = self.retry_policy.is_retryable(exc)
                if not retryable or retries >= self.retry_policy.max_retries:
                    status = "failed"
                    error_msg = f"{type(exc).__name__}: {exc}"
                    break

                delay = self.retry_policy.compute_backoff_s(retries, retry_after_s=retry_after_s)
                rem_after = deadline - time.monotonic()
                if rem_after <= 0 or delay >= rem_after:
                    status = "timeout"
                    error_msg = f"Timeout during retry backoff after {type(exc).__name__}: {exc}"
                    break

                if retry_after_s is not None and retry_after_s > 0 and self.retry_policy.respect_retry_after:
                    retry_after_respected += 1
                retries += 1
                backoff_total_s += delay
                time.sleep(delay)

        elapsed_s = round(time.monotonic() - t0, 4)
        record = {
            "episode_id": spec.episode_id,
            "model_id": spec.model_id,
            "task_id": spec.task_id,
            "arm_id": spec.arm_id,
            "config_hash": spec.config_hash,
            "status": status,
            "attempts": attempts,
            "retries": retries,
            "backoff_total_s": round(backoff_total_s, 4),
            "retry_after_respected": retry_after_respected,
            "elapsed_s": elapsed_s,
            "work_dir_name": work_dir.name,
            "result": result_val if status == "ok" else None,
            "error": error_msg,
        }
        self.store.append_record(record)
        return record

    def run(
        self,
        specs: list[EpisodeSpec],
        worker_fn: Callable[..., Any],
    ) -> ScheduleRunSummary:
        """Recover ledger, skip already-completed keys, and run pending specs concurrently."""
        t0 = time.monotonic()
        self.work_root.mkdir(parents=True, exist_ok=True)
        recovery = self.store.recover_and_load()
        completed_keys = set(recovery.completed_keys)

        # Deduplicate input specs by (episode_id, config_hash) while preserving order
        seen_batch: set[tuple[str, str]] = set()
        pending: list[EpisodeSpec] = []
        skipped_completed = 0
        for sp in specs:
            if sp.key in seen_batch:
                continue
            seen_batch.add(sp.key)
            if sp.key in completed_keys:
                skipped_completed += 1
                continue
            pending.append(sp)

        # Inspect worker_fn arity once to check optional cancel_event support
        try:
            sig = inspect.signature(worker_fn)
            params = list(sig.parameters.values())
            accepts_cancel = len(params) >= 3 or any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
            )
        except (TypeError, ValueError):
            accepts_cancel = False

        new_records: list[dict[str, Any]] = []
        if pending:
            pool_size = min(self.max_workers, len(pending))
            with ThreadPoolExecutor(max_workers=pool_size) as pool:
                futs = [
                    pool.submit(self._execute_one, sp, worker_fn, accepts_cancel)
                    for sp in pending
                ]
                for fut in as_completed(futs):
                    new_records.append(fut.result())

        wall_time_s = round(time.monotonic() - t0, 4)
        succeeded = sum(1 for r in new_records if r["status"] == "ok")
        failed = sum(1 for r in new_records if r["status"] == "failed")
        timed_out = sum(1 for r in new_records if r["status"] == "timeout")
        total_retries = sum(int(r["retries"]) for r in new_records)
        total_backoff_s = round(sum(float(r["backoff_total_s"]) for r in new_records), 4)
        retry_after_cnt = sum(int(r["retry_after_respected"]) for r in new_records)

        return ScheduleRunSummary(
            total_specs=len(seen_batch),
            skipped_completed=skipped_completed,
            executed=len(new_records),
            succeeded=succeeded,
            failed=failed,
            timed_out=timed_out,
            total_retries=total_retries,
            total_backoff_s=total_backoff_s,
            retry_after_respected_count=retry_after_cnt,
            corrupted_lines_repaired=recovery.corrupted_lines_repaired,
            wall_time_s=wall_time_s,
            peak_concurrency_by_model=self.rate_limiter.peak_concurrency_by_model,
            records=new_records,
        )


# ---------------------------------------------------------------------------
# Deterministic Offline 24-Episode Concurrency & Crash-Resume Benchmark
# ---------------------------------------------------------------------------

def _build_24_episode_specs(base_work_s: float = 0.12) -> list[EpisodeSpec]:
    models = ["model_alpha", "model_beta", "model_gamma"]
    tasks = ["T1_bracket", "T2_b31_node", "T3_housing", "T4_linkage"]
    arms = ["arm_baseline", "arm_v5_compact"]
    specs: list[EpisodeSpec] = []
    idx = 0
    for m in models:
        for t in tasks:
            for a in arms:
                idx += 1
                specs.append(
                    EpisodeSpec(
                        episode_id=f"ep_{idx:02d}_{m}_{t}_{a}",
                        model_id=m,
                        task_id=t,
                        arm_id=a,
                        payload={"work_s": base_work_s, "seed": idx},
                        timeout_s=5.0,
                    )
                )
    return specs


def run_concurrency_benchmark() -> dict[str, Any]:
    """Run deterministic offline 24-episode concurrency, fault-injection, timeout, and crash-resume benchmarks."""
    with tempfile.TemporaryDirectory(prefix="v5_conc_bench_") as tmp:
        root = Path(tmp)

        # --- Scenario A: 24-episode concurrent speedup + HTTP 429 (Retry-After) & 503 recovery ---
        specs_24 = _build_24_episode_specs(base_work_s=0.12)
        fault_429_ids = {specs_24[1].episode_id, specs_24[9].episode_id, specs_24[17].episode_id}
        fault_503_ids = {specs_24[4].episode_id, specs_24[20].episode_id}
        attempt_counter: dict[str, int] = {}
        counter_lock = threading.Lock()
        observed_work_dirs: dict[str, str] = {}

        def _worker_24(spec: EpisodeSpec, work_dir: Path) -> dict[str, Any]:
            with counter_lock:
                n = attempt_counter.get(spec.episode_id, 0) + 1
                attempt_counter[spec.episode_id] = n
            if n == 1 and spec.episode_id in fault_429_ids:
                raise TransientRateLimitError("Simulated 429", retry_after_s=0.06)
            if n == 1 and spec.episode_id in fault_503_ids:
                raise TransientServerError("Simulated 503", status_code=503)

            # Write isolated marker file inside episode work_dir to prove isolation
            marker = work_dir / "episode_marker.txt"
            marker.write_text(f"{spec.episode_id}:{spec.config_hash}", encoding="utf-8")
            time.sleep(float(spec.payload["work_s"]))
            assert marker.read_text(encoding="utf-8") == f"{spec.episode_id}:{spec.config_hash}"
            with counter_lock:
                observed_work_dirs[spec.episode_id] = str(work_dir)
            return {"ok_marker": True, "attempt": n}

        limits = {
            "model_alpha": ModelLimitConfig(max_concurrency=3, requests_per_second=60.0, burst=12),
            "model_beta": ModelLimitConfig(max_concurrency=3, requests_per_second=60.0, burst=12),
            "model_gamma": ModelLimitConfig(max_concurrency=3, requests_per_second=60.0, burst=12),
        }
        limiter = ModelRateLimiter(limits)
        retry_pol = RetryPolicy(max_retries=3, base_delay_s=0.02, max_delay_s=0.5, jitter="equal", rng_seed=42)
        store_a = AtomicJsonlStore(root / "scenario_a.jsonl")
        sched_a = ConcurrentEpisodeScheduler(
            store_a,
            root / "work_a",
            rate_limiter=limiter,
            retry_policy=retry_pol,
            max_workers=9,
        )
        sum_a = sched_a.run(specs_24, _worker_24)

        # Deterministic serial baseline time = sum of work_s + minimum injected Retry-After delays
        serial_baseline_s = round(sum(float(s.payload["work_s"]) for s in specs_24) + len(fault_429_ids) * 0.06, 4)
        speedup = round(serial_baseline_s / max(0.001, sum_a.wall_time_s), 2)
        per_model_cap_respected = all(
            peak <= limits[m].max_concurrency for m, peak in sum_a.peak_concurrency_by_model.items()
        )
        unique_work_dirs = len(set(observed_work_dirs.values()))

        # --- Scenario B: Per-episode timeout circuit breaker isolation ---
        store_b = AtomicJsonlStore(root / "scenario_b.jsonl")
        specs_b = [
            EpisodeSpec("ep_hang", "model_alpha", "T_hang", "arm_1", payload={"sleep_s": 2.0}, timeout_s=0.15),
            EpisodeSpec("ep_fast_1", "model_alpha", "T_fast", "arm_1", payload={"sleep_s": 0.06}, timeout_s=2.0),
            EpisodeSpec("ep_fast_2", "model_beta", "T_fast", "arm_1", payload={"sleep_s": 0.06}, timeout_s=2.0),
            EpisodeSpec("ep_fast_3", "model_gamma", "T_fast", "arm_1", payload={"sleep_s": 0.06}, timeout_s=2.0),
        ]

        def _worker_timeout(spec: EpisodeSpec, work_dir: Path, cancel_ev: threading.Event) -> dict[str, Any]:
            cancel_ev.wait(timeout=float(spec.payload["sleep_s"]))
            return {"slept": spec.payload["sleep_s"]}

        sched_b = ConcurrentEpisodeScheduler(
            store_b,
            root / "work_b",
            rate_limiter=ModelRateLimiter(limits),
            retry_policy=RetryPolicy(max_retries=0),
            max_workers=4,
        )
        sum_b = sched_b.run(specs_b, _worker_timeout)

        # --- Scenario C: Mid-run crash + truncated JSONL tail + zero-duplicate resume ---
        store_c = AtomicJsonlStore(root / "scenario_c.jsonl")
        specs_c = _build_24_episode_specs(base_work_s=0.03)
        exec_counts: dict[str, int] = {}
        exec_lock = threading.Lock()

        def _worker_resume(spec: EpisodeSpec, work_dir: Path) -> dict[str, Any]:
            with exec_lock:
                exec_counts[spec.episode_id] = exec_counts.get(spec.episode_id, 0) + 1
            time.sleep(float(spec.payload["work_s"]))
            return {"completed": spec.episode_id}

        # Phase 1: complete 14 of 24 episodes
        sched_c1 = ConcurrentEpisodeScheduler(
            store_c,
            root / "work_c",
            rate_limiter=ModelRateLimiter(limits),
            retry_policy=RetryPolicy(max_retries=2, base_delay_s=0.01, rng_seed=7),
            max_workers=9,
        )
        sum_c1 = sched_c1.run(specs_c[:14], _worker_resume)

        # Simulate mid-write crash by appending a half-written truncated JSON tail line
        with open(store_c.path, "ab") as fh:
            fh.write(b'{"episode_id":"ep_15_crashed","config_hash":"deadbeef","status":"o')
            fh.flush()

        # Phase 2: restart scheduler with all 24 specs -> must repair tail, skip 14, run 10
        sched_c2 = ConcurrentEpisodeScheduler(
            store_c,
            root / "work_c",
            rate_limiter=ModelRateLimiter(limits),
            retry_policy=RetryPolicy(max_retries=2, base_delay_s=0.01, rng_seed=7),
            max_workers=9,
        )
        sum_c2 = sched_c2.run(specs_c, _worker_resume)
        final_recovery = store_c.recover_and_load()
        final_ok_keys = final_recovery.completed_keys
        duplicate_executions = sum(max(0, c - 1) for c in exec_counts.values())

        return {
            "scenario_a_24ep_concurrency": {
                "total_episodes": sum_a.total_specs,
                "succeeded": sum_a.succeeded,
                "failed": sum_a.failed,
                "timed_out": sum_a.timed_out,
                "injected_429_count": len(fault_429_ids),
                "injected_503_count": len(fault_503_ids),
                "total_retries": sum_a.total_retries,
                "retry_after_respected_count": sum_a.retry_after_respected_count,
                "total_backoff_s": sum_a.total_backoff_s,
                "serial_baseline_s": serial_baseline_s,
                "concurrent_wall_time_s": sum_a.wall_time_s,
                "speedup_factor": speedup,
                "peak_concurrency_by_model": sum_a.peak_concurrency_by_model,
                "per_model_cap_respected": per_model_cap_respected,
                "unique_isolated_work_dirs": unique_work_dirs,
            },
            "scenario_b_timeout_isolation": {
                "total_episodes": sum_b.total_specs,
                "succeeded": sum_b.succeeded,
                "timed_out": sum_b.timed_out,
                "wall_time_s": sum_b.wall_time_s,
                "hanging_episode_duration_s": 2.0,
                "timeout_fuse_isolated": (sum_b.succeeded == 3 and sum_b.timed_out == 1 and sum_b.wall_time_s < 1.0),
            },
            "scenario_c_crash_resume_24ep": {
                "phase1_completed": sum_c1.succeeded,
                "injected_truncated_tail_lines": 1,
                "phase2_corrupted_lines_repaired": sum_c2.corrupted_lines_repaired,
                "phase2_skipped_completed": sum_c2.skipped_completed,
                "phase2_executed_remaining": sum_c2.executed,
                "phase2_succeeded": sum_c2.succeeded,
                "final_unique_ok_records": len(final_ok_keys),
                "final_total_valid_lines": final_recovery.valid_lines,
                "final_corrupted_lines": final_recovery.corrupted_lines_repaired,
                "duplicate_executions": duplicate_executions,
                "zero_loss_zero_dup_verified": (
                    len(final_ok_keys) == 24
                    and final_recovery.valid_lines == 24
                    and final_recovery.corrupted_lines_repaired == 0
                    and duplicate_executions == 0
                    and sum_c2.corrupted_lines_repaired == 1
                    and sum_c2.skipped_completed == 14
                    and sum_c2.executed == 10
                ),
            },
        }


__all__ = [
    "AtomicJsonlStore",
    "ConcurrentEpisodeScheduler",
    "EpisodeSpec",
    "ModelLimitConfig",
    "ModelRateLimiter",
    "NonRetryableError",
    "RecoveryResult",
    "RetryPolicy",
    "ScheduleRunSummary",
    "TokenBucket",
    "TransientRateLimitError",
    "TransientServerError",
    "compute_config_hash",
    "run_concurrency_benchmark",
]
