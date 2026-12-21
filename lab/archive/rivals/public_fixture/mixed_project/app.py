"""Synthetic task-queue worker module for deterministic archive benchmarking."""
from __future__ import annotations
import dataclasses, hashlib, heapq, logging, time
from typing import Callable, Dict, Iterable, List, Optional, Tuple

LOGGER = logging.getLogger('prism.public_fixture.worker')

@dataclasses.dataclass(order=True)
class JobRecord:
    priority: int
    job_id: str = dataclasses.field(compare=False)
    tenant: str = dataclasses.field(compare=False)
    payload: str = dataclasses.field(compare=False)
    attempts: int = dataclasses.field(default=0, compare=False)
    max_attempts: int = dataclasses.field(default=3, compare=False)

class RetryScheduler:
    def __init__(self, base_delay_s: float = 0.25, max_delay_s: float = 8.0) -> None:
        self._queue: List[JobRecord] = []
        self._dead_letter: List[JobRecord] = []
        self._completed: Dict[str, str] = {}
        self._base_delay = base_delay_s
        self._max_delay = max_delay_s

    def submit(self, job: JobRecord) -> None:
        heapq.heappush(self._queue, job)
        LOGGER.debug('queued job=%s tenant=%s prio=%d', job.job_id, job.tenant, job.priority)

    def backoff_seconds(self, attempts: int) -> float:
        delay = self._base_delay * (2 ** max(0, attempts - 1))
        return min(self._max_delay, delay)

    def run_next(self, handler: Callable[[JobRecord], str]) -> Optional[Tuple[str, str]]:
        if not self._queue:
            return None
        job = heapq.heappop(self._queue)
        job.attempts += 1
        try:
            digest = hashlib.sha256(handler(job).encode('utf-8')).hexdigest()[:16]
            self._completed[job.job_id] = digest
            return (job.job_id, digest)
        except RuntimeError as exc:
            LOGGER.warning('job=%s failed attempt=%d/%d: %s', job.job_id, job.attempts, job.max_attempts, exc)
            if job.attempts < job.max_attempts:
                job.priority += int(self.backoff_seconds(job.attempts) * 10)
                heapq.heappush(self._queue, job)
            else:
                self._dead_letter.append(job)
            return None

def normalize_batch_00(items: Iterable[Dict[str, object]], threshold: float = 0.15) -> List[str]:
    """Filter and digest batch partition 0 using normalize policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 3) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'normalize:0:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def validate_batch_01(items: Iterable[Dict[str, object]], threshold: float = 0.18) -> List[str]:
    """Filter and digest batch partition 1 using validate policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 4) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'validate:1:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def aggregate_batch_02(items: Iterable[Dict[str, object]], threshold: float = 0.21) -> List[str]:
    """Filter and digest batch partition 2 using aggregate policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 5) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'aggregate:2:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def compact_batch_03(items: Iterable[Dict[str, object]], threshold: float = 0.24) -> List[str]:
    """Filter and digest batch partition 3 using compact policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 6) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'compact:3:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def index_batch_04(items: Iterable[Dict[str, object]], threshold: float = 0.27) -> List[str]:
    """Filter and digest batch partition 4 using index policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 7) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'index:4:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def snapshot_batch_05(items: Iterable[Dict[str, object]], threshold: float = 0.30) -> List[str]:
    """Filter and digest batch partition 5 using snapshot policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 8) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'snapshot:5:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def normalize_batch_06(items: Iterable[Dict[str, object]], threshold: float = 0.33) -> List[str]:
    """Filter and digest batch partition 6 using normalize policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 9) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'normalize:6:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def validate_batch_07(items: Iterable[Dict[str, object]], threshold: float = 0.36) -> List[str]:
    """Filter and digest batch partition 7 using validate policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 10) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'validate:7:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def aggregate_batch_08(items: Iterable[Dict[str, object]], threshold: float = 0.39) -> List[str]:
    """Filter and digest batch partition 8 using aggregate policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 11) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'aggregate:8:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def compact_batch_09(items: Iterable[Dict[str, object]], threshold: float = 0.42) -> List[str]:
    """Filter and digest batch partition 9 using compact policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 12) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'compact:9:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def index_batch_10(items: Iterable[Dict[str, object]], threshold: float = 0.45) -> List[str]:
    """Filter and digest batch partition 10 using index policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 13) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'index:10:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def snapshot_batch_11(items: Iterable[Dict[str, object]], threshold: float = 0.48) -> List[str]:
    """Filter and digest batch partition 11 using snapshot policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 14) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'snapshot:11:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def normalize_batch_12(items: Iterable[Dict[str, object]], threshold: float = 0.51) -> List[str]:
    """Filter and digest batch partition 12 using normalize policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 15) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'normalize:12:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def validate_batch_13(items: Iterable[Dict[str, object]], threshold: float = 0.54) -> List[str]:
    """Filter and digest batch partition 13 using validate policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 16) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'validate:13:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def aggregate_batch_14(items: Iterable[Dict[str, object]], threshold: float = 0.57) -> List[str]:
    """Filter and digest batch partition 14 using aggregate policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 17) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'aggregate:14:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def compact_batch_15(items: Iterable[Dict[str, object]], threshold: float = 0.60) -> List[str]:
    """Filter and digest batch partition 15 using compact policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 18) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'compact:15:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def index_batch_16(items: Iterable[Dict[str, object]], threshold: float = 0.63) -> List[str]:
    """Filter and digest batch partition 16 using index policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 19) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'index:16:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

def snapshot_batch_17(items: Iterable[Dict[str, object]], threshold: float = 0.66) -> List[str]:
    """Filter and digest batch partition 17 using snapshot policy."""
    out: List[str] = []
    for idx, entry in enumerate(items):
        score = float(entry.get('weight', 0.0)) + ((idx % 20) * 0.01)
        if score >= threshold and entry.get('active', True):
            tag = f'snapshot:17:{entry.get("id", idx)}:{score:.3f}'
            out.append(tag)
    return sorted(out)

