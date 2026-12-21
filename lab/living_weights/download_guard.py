#!/usr/bin/env python3
"""Durable, fail-closed 100 GB download coordinator and bounded streaming downloader.

Threat-model notes:
- Single-file deletion/tampering fails closed via sentinel + seal SHA-256 checks.
  Restoring a matching old (ledger, seal) snapshot pair requires same-host write
  access to the state directory; no external append-only witness is assumed.
- OS TCP / http.client receive buffers may deliver bytes slightly ahead of the
  1-byte application-level chunked-overflow probe if a server ignores framing.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import urllib.parse
import uuid
from pathlib import Path
from typing import Callable, Iterator

DEFAULT_STATE_DIR = Path("/Users/rcourson/Documents/Vibe/Prism/.living-weights-state")
DEFAULT_CEILING_BYTES = 100_000_000_000  # 100 decimal GB
LEDGER_FILENAME = "download_ledger.json"
SENTINEL_FILENAME = "download_ledger.initialized"
SEAL_FILENAME = "download_ledger.seal"
LOCK_FILENAME = "download_ledger.lock"
SCHEMA_VERSION = 1
CHUNK_BYTES = 65_536
CHARGE_FLUSH_BYTES = 4 * 1024 * 1024
MAX_REDIRECTS = 5
HTTP_TIMEOUT_SECONDS = 30.0
CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")


class LedgerError(RuntimeError):
    """Raised when the ledger is uninitialized, missing, corrupt, or tampered with."""


class QuotaExceededError(RuntimeError):
    """Raised when a reservation or download would exceed the byte ceiling or reservation."""


class TransferRejectedError(RuntimeError):
    """Raised when a server response violates redirect, encoding, Range, or length guards."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _paths(state_dir: Path) -> tuple[Path, Path, Path, Path]:
    return (
        state_dir / LEDGER_FILENAME,
        state_dir / SENTINEL_FILENAME,
        state_dir / SEAL_FILENAME,
        state_dir / LOCK_FILENAME,
    )


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: Path, payload: dict) -> bytes:
    data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with open(tmp_path, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(path.parent)
    return data


@contextlib.contextmanager
def _locked_state(state_dir: Path) -> Iterator[None]:
    if not state_dir.exists():
        raise LedgerError(f"state directory does not exist: {state_dir}")
    _, _, _, lock_path = _paths(state_dir)
    with open(lock_path, "a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LedgerError(f"corrupt ledger field {name!r}: expected non-negative int, got {value!r}")
    return value


def _validate_and_load_unlocked(state_dir: Path) -> dict:
    ledger_path, sentinel_path, seal_path, _ = _paths(state_dir)
    if not sentinel_path.exists():
        raise LedgerError(f"ledger not initialized (missing sentinel {sentinel_path})")
    if not ledger_path.exists():
        raise LedgerError(f"FAIL-CLOSED: sentinel exists but ledger is missing: {ledger_path}")
    if not seal_path.exists():
        raise LedgerError(f"FAIL-CLOSED: sentinel exists but seal is missing: {seal_path}")

    try:
        sentinel = json.loads(sentinel_path.read_text(encoding="utf-8"))
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        raw_ledger = ledger_path.read_bytes()
        ledger = json.loads(raw_ledger.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LedgerError(f"FAIL-CLOSED: unreadable or corrupt ledger state: {exc}") from exc

    if not isinstance(sentinel, dict) or not isinstance(seal, dict) or not isinstance(ledger, dict):
        raise LedgerError("FAIL-CLOSED: ledger/sentinel/seal must be JSON objects")

    if sentinel.get("schema_version") != SCHEMA_VERSION or ledger.get("schema_version") != SCHEMA_VERSION:
        raise LedgerError("FAIL-CLOSED: unsupported schema version")

    expected_ceiling = _require_nonneg_int(sentinel.get("ceiling_bytes"), "sentinel.ceiling_bytes")
    ceiling = _require_nonneg_int(ledger.get("ceiling_bytes"), "ceiling_bytes")
    if ceiling != expected_ceiling:
        raise LedgerError(f"FAIL-CLOSED: ceiling mismatch ({ceiling} != sentinel {expected_ceiling})")

    raw_hash = _sha256_hex(raw_ledger)
    if seal.get("ledger_file_sha256") != raw_hash:
        raise LedgerError("FAIL-CLOSED: ledger file SHA-256 does not match seal")

    ledger_seq = _require_nonneg_int(ledger.get("seq"), "seq")
    seal_seq = _require_nonneg_int(seal.get("seq"), "seal.seq")
    if ledger_seq != seal_seq:
        raise LedgerError(f"FAIL-CLOSED: ledger seq {ledger_seq} != seal seq {seal_seq}")

    spent = _require_nonneg_int(ledger.get("spent_bytes"), "spent_bytes")
    reservations = ledger.get("reservations")
    if not isinstance(reservations, dict):
        raise LedgerError("FAIL-CLOSED: reservations must be a dict")

    sum_charged = 0
    for res_id, res in reservations.items():
        if not isinstance(res, dict) or res.get("id") != res_id:
            raise LedgerError(f"FAIL-CLOSED: corrupt reservation entry {res_id!r}")
        max_bytes = _require_nonneg_int(res.get("max_bytes"), f"reservations.{res_id}.max_bytes")
        charged = _require_nonneg_int(res.get("charged_bytes"), f"reservations.{res_id}.charged_bytes")
        overrun = _require_nonneg_int(res.get("overrun_bytes", 0), f"reservations.{res_id}.overrun_bytes")
        if max_bytes <= 0:
            raise LedgerError(f"FAIL-CLOSED: reservation {res_id!r} has non-positive max_bytes")
        if charged > max_bytes + overrun:
            raise LedgerError(f"FAIL-CLOSED: reservation {res_id!r} charged_bytes exceeds max_bytes + overrun")
        if res.get("status") not in {"active", "released", "uncertain"}:
            raise LedgerError(f"FAIL-CLOSED: reservation {res_id!r} has invalid status {res.get('status')!r}")
        sum_charged += charged

    if sum_charged != spent:
        raise LedgerError(f"FAIL-CLOSED: spent_bytes ({spent}) != sum(charged_bytes) ({sum_charged})")

    return ledger


def _save_unlocked(state_dir: Path, ledger: dict) -> None:
    ledger_path, _, seal_path, _ = _paths(state_dir)
    ledger["seq"] += 1
    ledger["updated_utc"] = _utc_now()
    raw_ledger = _atomic_write_json(ledger_path, ledger)
    seal = {
        "schema_version": SCHEMA_VERSION,
        "seq": ledger["seq"],
        "ledger_file_sha256": _sha256_hex(raw_ledger),
        "updated_utc": ledger["updated_utc"],
    }
    _atomic_write_json(seal_path, seal)


def _reservation_hold_bytes(res: dict) -> int:
    status = res["status"]
    if status == "released":
        return 0
    return max(0, res["max_bytes"] - res["charged_bytes"])


def _ledger_totals(ledger: dict) -> dict:
    spent = ledger["spent_bytes"]
    reserved = sum(_reservation_hold_bytes(r) for r in ledger["reservations"].values())
    uncertain_held = sum(
        _reservation_hold_bytes(r)
        for r in ledger["reservations"].values()
        if r["status"] == "uncertain" or r.get("in_flight", False)
    )
    ceiling = ledger["ceiling_bytes"]
    remaining = max(0, ceiling - spent - reserved)
    disk_bytes = _tracked_disk_bytes(ledger)
    return {
        "ceiling_bytes": ceiling,
        "spent_bytes": spent,
        "reserved_bytes": reserved,
        "uncertain_held_bytes": uncertain_held,
        "committed_bytes": spent + reserved,
        "remaining_bytes": remaining,
        "over_ceiling_bytes": max(0, spent + reserved - ceiling),
        "disk_usage_bytes": disk_bytes,
        "active_reservations": sum(1 for r in ledger["reservations"].values() if r["status"] == "active"),
        "uncertain_reservations": sum(1 for r in ledger["reservations"].values() if r["status"] == "uncertain"),
        "released_reservations": sum(1 for r in ledger["reservations"].values() if r["status"] == "released"),
        "seq": ledger["seq"],
    }


def _tracked_disk_bytes(ledger: dict) -> int:
    seen: set[Path] = set()
    total = 0
    for res in ledger["reservations"].values():
        if res.get("opaque"):
            continue
        for path_str in res.get("local_paths", []):
            path = Path(path_str)
            if path in seen:
                continue
            seen.add(path)
            if path.is_file():
                total += path.stat().st_size
    return total


def init_ledger(state_dir: Path = DEFAULT_STATE_DIR, ceiling_bytes: int = DEFAULT_CEILING_BYTES) -> dict:
    if ceiling_bytes <= 0:
        raise ValueError(f"ceiling_bytes must be positive, got {ceiling_bytes}")
    state_dir.mkdir(parents=True, exist_ok=True)
    with _locked_state(state_dir):
        ledger_path, sentinel_path, seal_path, _ = _paths(state_dir)
        existing = [p for p in (ledger_path, sentinel_path, seal_path) if p.exists()]
        if existing:
            raise LedgerError(f"refusing to re-initialize existing ledger state: {[str(p) for p in existing]}")
        now = _utc_now()
        ledger = {
            "schema_version": SCHEMA_VERSION,
            "seq": 0,
            "ceiling_bytes": ceiling_bytes,
            "spent_bytes": 0,
            "created_utc": now,
            "updated_utc": now,
            "reservations": {},
        }
        raw_ledger = _atomic_write_json(ledger_path, ledger)
        seal = {
            "schema_version": SCHEMA_VERSION,
            "seq": 0,
            "ledger_file_sha256": _sha256_hex(raw_ledger),
            "updated_utc": now,
        }
        _atomic_write_json(seal_path, seal)
        sentinel = {
            "schema_version": SCHEMA_VERSION,
            "ceiling_bytes": ceiling_bytes,
            "created_utc": now,
            "ledger_file": LEDGER_FILENAME,
        }
        _atomic_write_json(sentinel_path, sentinel)
        return _ledger_totals(ledger)


def get_status(state_dir: Path = DEFAULT_STATE_DIR) -> dict:
    with _locked_state(state_dir):
        ledger = _validate_and_load_unlocked(state_dir)
        return _ledger_totals(ledger)


def reserve(
    label: str,
    max_bytes: int,
    *,
    opaque: bool = False,
    reservation_id: str | None = None,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> dict:
    if not label:
        raise ValueError("label must be non-empty")
    if isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")

    res_id = reservation_id or f"res-{uuid.uuid4().hex[:12]}"
    with _locked_state(state_dir):
        ledger = _validate_and_load_unlocked(state_dir)
        if res_id in ledger["reservations"]:
            raise ValueError(f"reservation id already exists: {res_id}")
        totals = _ledger_totals(ledger)
        if totals["spent_bytes"] + totals["reserved_bytes"] + max_bytes > ledger["ceiling_bytes"]:
            raise QuotaExceededError(
                f"reservation {res_id!r} for {max_bytes} B rejected: "
                f"spent={totals['spent_bytes']} + reserved={totals['reserved_bytes']} + {max_bytes} "
                f"> ceiling={ledger['ceiling_bytes']} (remaining={totals['remaining_bytes']})"
            )

        entry: dict = {
            "id": res_id,
            "label": label,
            "opaque": opaque,
            "status": "active",
            "in_flight": False,
            "max_bytes": max_bytes,
            "charged_bytes": 0,
            "overrun_bytes": 0,
            "attempts": 0,
            "created_utc": _utc_now(),
            "events": [],
        }
        if not opaque:
            entry["local_paths"] = []
        ledger["reservations"][res_id] = entry
        _save_unlocked(state_dir, ledger)
        return {"reservation_id": res_id, "opaque": opaque, "max_bytes": max_bytes, "totals": _ledger_totals(ledger)}


def _open_connection(parsed: urllib.parse.SplitResult) -> http.client.HTTPConnection:
    if parsed.scheme == "http":
        return http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=HTTP_TIMEOUT_SECONDS)
    if parsed.scheme == "https":
        ctx = ssl.create_default_context()
        return http.client.HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=HTTP_TIMEOUT_SECONDS, context=ctx)
    raise TransferRejectedError(f"unsupported URL scheme: {parsed.scheme!r}")


def _request_target(parsed: urllib.parse.SplitResult) -> str:
    path = parsed.path or "/"
    if parsed.query:
        return f"{path}?{parsed.query}"
    return path


def _follow_redirects_once(
    method: str,
    url: str,
    headers: dict[str, str],
    max_redirects: int = MAX_REDIRECTS,
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse, str, list[str]]:
    visited: set[str] = set()
    chain: list[str] = []
    current_url = url
    for _ in range(max_redirects + 1):
        if current_url in visited:
            raise TransferRejectedError(f"redirect loop detected at {current_url}")
        visited.add(current_url)
        chain.append(current_url)

        parsed = urllib.parse.urlsplit(current_url)
        if not parsed.hostname:
            raise TransferRejectedError(f"invalid URL: {current_url!r}")
        conn = _open_connection(parsed)
        try:
            conn.request(method, _request_target(parsed), headers=headers)
            resp = conn.getresponse()
        except Exception:
            conn.close()
            raise

        if resp.status in {301, 302, 303, 307, 308}:
            location = resp.getheader("Location")
            resp.close()
            conn.close()
            if not location:
                raise TransferRejectedError(f"redirect {resp.status} missing Location header")
            if len(chain) > max_redirects:
                raise TransferRejectedError(f"redirect limit exceeded ({max_redirects})")
            current_url = urllib.parse.urljoin(current_url, location)
            continue

        return conn, resp, current_url, chain

    raise TransferRejectedError(f"redirect limit exceeded ({max_redirects})")


def _parse_content_length(resp: http.client.HTTPResponse) -> int | None:
    raw = resp.getheader("Content-Length")
    if raw is None:
        return None
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise TransferRejectedError(f"invalid Content-Length header: {raw!r}") from exc
    if value < 0:
        raise TransferRejectedError(f"negative Content-Length header: {value}")
    return value


def _check_identity_encoding(resp: http.client.HTTPResponse) -> None:
    enc = resp.getheader("Content-Encoding")
    if enc is not None and enc.strip().lower() != "identity":
        raise TransferRejectedError(f"refusing non-identity Content-Encoding: {enc!r}")


def _parse_content_range(header: str) -> tuple[int, int, int | None]:
    match = CONTENT_RANGE_RE.match(header.strip())
    if not match:
        raise TransferRejectedError(f"invalid Content-Range header: {header!r}")
    start = int(match.group(1))
    end = int(match.group(2))
    total = None if match.group(3) == "*" else int(match.group(3))
    if end < start:
        raise TransferRejectedError(f"inverted Content-Range header: {header!r}")
    return start, end, total


@dataclasses.dataclass
class DownloadResult:
    reservation_id: str
    bytes_received: int
    overrun_bytes: int
    status: str
    sha256: str | None
    final_url: str | None
    redirects: int
    range_used: str | None
    totals: dict


def _charge_delta_unlocked(
    state_dir: Path,
    res_id: str,
    delta: int,
    *,
    overrun_delta: int = 0,
) -> None:
    if delta == 0 and overrun_delta == 0:
        return
    ledger = _validate_and_load_unlocked(state_dir)
    res = ledger["reservations"][res_id]
    res["charged_bytes"] += delta
    res["overrun_bytes"] += overrun_delta
    ledger["spent_bytes"] += delta
    _save_unlocked(state_dir, ledger)


def _record_attempt_start(state_dir: Path, res_id: str, dest: Path) -> tuple[int, bool]:
    with _locked_state(state_dir):
        ledger = _validate_and_load_unlocked(state_dir)
        if res_id not in ledger["reservations"]:
            raise LedgerError(f"unknown reservation id: {res_id}")
        res = ledger["reservations"][res_id]
        if res["status"] != "active":
            raise QuotaExceededError(f"reservation {res_id!r} is not active (status={res['status']})")
        if res.get("in_flight"):
            raise QuotaExceededError(f"reservation {res_id!r} already has an in-flight transfer")
        remaining_hold = res["max_bytes"] - res["charged_bytes"]
        if remaining_hold <= 0:
            raise QuotaExceededError(f"reservation {res_id!r} has 0 remaining allowance")
        res["in_flight"] = True
        res["attempts"] += 1
        if not res["opaque"]:
            dest_str = str(dest.resolve())
            if dest_str not in res["local_paths"]:
                res["local_paths"].append(dest_str)
        _save_unlocked(state_dir, ledger)
        return remaining_hold, bool(res["opaque"])


def _record_attempt_end(
    state_dir: Path,
    res_id: str,
    bytes_received: int,
    overrun_bytes: int,
    outcome: str,
    *,
    uncertain: bool,
    auto_reconcile: bool,
    final_url: str | None,
    redirects: int,
    range_used: str | None,
    payload_sha256: str | None,
) -> dict:
    with _locked_state(state_dir):
        ledger = _validate_and_load_unlocked(state_dir)
        res = ledger["reservations"][res_id]
        res["in_flight"] = False
        if uncertain:
            res["status"] = "uncertain"
        elif auto_reconcile and res["status"] == "active":
            res["status"] = "released"
            res["released_utc"] = _utc_now()

        event: dict = {
            "ts": _utc_now(),
            "outcome": outcome,
            "bytes_received": bytes_received,
            "overrun_bytes": overrun_bytes,
            "redirects": redirects,
            "range_used": range_used,
        }
        if not res["opaque"]:
            event["final_url"] = final_url
            if payload_sha256 is not None:
                event["sha256"] = payload_sha256
        elif outcome != "ok":
            # Strip URLs/paths/headers from error messages stored for opaque blind-eval reservations.
            event["outcome"] = outcome.split(":", 1)[0]
        res["events"].append(event)
        _save_unlocked(state_dir, ledger)
        return _ledger_totals(ledger)


def _charge_bytes(state_dir: Path, res_id: str, delta: int, overrun_delta: int = 0) -> None:
    with _locked_state(state_dir):
        _charge_delta_unlocked(state_dir, res_id, delta, overrun_delta=overrun_delta)


def _preflight_inspect(
    url: str,
    remaining_hold: int,
    range_start: int | None,
    range_end: int | None,
    *,
    allow_head_fallback: bool,
    on_probe_bytes: Callable[[int], None] | None = None,
) -> tuple[str, int, int | None, bool, int]:
    """Inspect redirects, Content-Length, and Range support before streaming payload.

    Returns (final_url, redirect_count, expected_bytes, supports_range, probe_bytes_charged).
    """
    headers = {"Accept-Encoding": "identity", "Connection": "close"}
    conn, resp, final_url, chain = _follow_redirects_once("HEAD", url, headers)
    probe_bytes = 0
    try:
        redirects = len(chain) - 1
        if resp.status == 200:
            _check_identity_encoding(resp)
            content_length = _parse_content_length(resp)
            supports_range = (resp.getheader("Accept-Ranges") or "").strip().lower() == "bytes"
            if range_start is not None:
                if not supports_range:
                    raise TransferRejectedError("Range requested but server did not advertise Accept-Ranges: bytes")
                if range_end is not None:
                    expected = range_end - range_start + 1
                    if expected > remaining_hold:
                        raise QuotaExceededError(f"requested range ({expected} B) exceeds remaining hold ({remaining_hold} B)")
                else:
                    if content_length is None:
                        expected = None
                    else:
                        if range_start >= content_length:
                            raise TransferRejectedError(f"range_start {range_start} >= Content-Length {content_length}")
                        expected = content_length - range_start
                        if expected > remaining_hold:
                            raise QuotaExceededError(f"remaining range ({expected} B) exceeds remaining hold ({remaining_hold} B)")
            else:
                expected = content_length
                if content_length is not None and content_length > remaining_hold:
                    raise QuotaExceededError(f"HEAD Content-Length ({content_length} B) exceeds remaining hold ({remaining_hold} B)")
            return final_url, redirects, expected, supports_range, probe_bytes

        if resp.status not in {405, 501} or not allow_head_fallback:
            raise TransferRejectedError(f"HEAD preflight failed with HTTP {resp.status}")
    finally:
        resp.close()
        conn.close()

    # Fallback: 1-byte Range GET probe (charges 1 byte if server sends payload).
    probe_headers = {"Accept-Encoding": "identity", "Range": "bytes=0-0", "Connection": "close"}
    conn, resp, final_url, chain = _follow_redirects_once("GET", url, probe_headers)
    try:
        redirects = len(chain) - 1
        _check_identity_encoding(resp)
        if resp.status == 206:
            content_range = resp.getheader("Content-Range")
            if not content_range:
                raise TransferRejectedError("206 probe missing Content-Range header")
            start, end, total = _parse_content_range(content_range)
            if start != 0 or end != 0:
                raise TransferRejectedError(f"server ignored 0-0 probe Range (got {content_range!r})")
            sample = resp.read(min(1, remaining_hold))
            probe_bytes = len(sample)
            if probe_bytes and on_probe_bytes is not None:
                on_probe_bytes(probe_bytes)
            if range_start is not None:
                expected = (range_end - range_start + 1) if range_end is not None else (
                    None if total is None else total - range_start
                )
            else:
                expected = total
            if expected is not None and expected > remaining_hold - probe_bytes:
                raise QuotaExceededError(
                    f"probe total ({expected} B) exceeds remaining hold ({remaining_hold - probe_bytes} B)"
                )
            return final_url, redirects, expected, True, probe_bytes
        if resp.status == 200:
            raise TransferRejectedError("server ignored Range probe (returned 200 OK instead of 206)")
        raise TransferRejectedError(f"Range probe failed with HTTP {resp.status}")
    finally:
        resp.close()
        conn.close()


def download(
    reservation_id: str,
    url: str,
    dest: Path,
    *,
    range_start: int | None = None,
    range_end: int | None = None,
    auto_reconcile: bool = False,
    allow_head_fallback: bool = True,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> DownloadResult:
    if range_end is not None and range_start is None:
        raise ValueError("range_end requires range_start")
    if range_start is not None and range_start < 0:
        raise ValueError("range_start must be >= 0")
    if range_end is not None and range_end < range_start:
        raise ValueError("range_end must be >= range_start")

    range_header: str | None = None
    if range_start is not None:
        range_header = f"bytes={range_start}-" if range_end is None else f"bytes={range_start}-{range_end}"

    remaining_hold, is_opaque = _record_attempt_start(state_dir, reservation_id, dest)
    bytes_received = 0
    charged_so_far = 0
    overrun_bytes = 0
    redirects = 0
    final_url: str | None = None
    payload_sha256: str | None = None
    outcome = "error"
    uncertain = False
    conn: http.client.HTTPConnection | None = None
    resp: http.client.HTTPResponse | None = None
    tmp_dest = dest.with_name(f".{dest.name}.part.{os.getpid()}.{uuid.uuid4().hex}")

    def flush_charge(overrun_delta: int = 0) -> None:
        nonlocal charged_so_far
        delta = bytes_received - charged_so_far
        if delta or overrun_delta:
            _charge_bytes(state_dir, reservation_id, delta, overrun_delta=overrun_delta)
            charged_so_far += delta

    def record_probe(count: int) -> None:
        nonlocal bytes_received
        bytes_received += count
        flush_charge()

    try:
        final_url, redirects, expected_bytes, supports_range, _ = _preflight_inspect(
            url,
            remaining_hold,
            range_start,
            range_end,
            allow_head_fallback=allow_head_fallback,
            on_probe_bytes=record_probe,
        )
        if range_header and not supports_range:
            raise TransferRejectedError("Range requested but server did not advertise Accept-Ranges: bytes")

        req_headers = {"Accept-Encoding": "identity", "Connection": "close"}
        if range_header:
            req_headers["Range"] = range_header

        conn, resp, final_url, get_chain = _follow_redirects_once(
            "GET", final_url, req_headers, max_redirects=max(0, MAX_REDIRECTS - redirects)
        )
        redirects += len(get_chain) - 1
        _check_identity_encoding(resp)

        budget = remaining_hold - bytes_received
        declared_length = _parse_content_length(resp)
        if range_header is not None:
            if resp.status != 206:
                raise TransferRejectedError(
                    f"server ignored Range header ({range_header}): returned HTTP {resp.status}"
                )
            content_range = resp.getheader("Content-Range")
            if not content_range:
                raise TransferRejectedError("HTTP 206 response missing Content-Range header")
            cr_start, cr_end, _ = _parse_content_range(content_range)
            if cr_start != range_start:
                raise TransferRejectedError(f"Content-Range start {cr_start} != requested {range_start}")
            if range_end is not None and cr_end != range_end:
                raise TransferRejectedError(f"Content-Range end {cr_end} != requested {range_end}")
            slice_len = cr_end - cr_start + 1
            if slice_len > budget:
                raise QuotaExceededError(f"Content-Range slice ({slice_len} B) exceeds remaining hold ({budget} B)")
            expected_bytes = slice_len
        elif resp.status != 200:
            raise TransferRejectedError(f"GET failed with HTTP {resp.status}")

        if declared_length is not None and declared_length > budget:
            raise QuotaExceededError(f"GET Content-Length ({declared_length} B) exceeds remaining hold ({budget} B)")
        if expected_bytes is not None and declared_length is not None and declared_length != expected_bytes:
            raise TransferRejectedError(
                f"Content-Length ({declared_length}) mismatches expected length ({expected_bytes})"
            )

        dest.parent.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        streamed = 0
        with open(tmp_dest, "wb") as out:
            while True:
                allowance_left = budget - streamed
                if allowance_left == 0:
                    extra = resp.read(1)
                    if extra:
                        streamed += len(extra)
                        bytes_received += len(extra)
                        overrun_bytes += len(extra)
                        flush_charge(overrun_delta=len(extra))
                        raise QuotaExceededError(
                            f"server exceeded reserved byte cap (extra={len(extra)} B over {budget} B)"
                        )
                    break
                chunk = resp.read(min(CHUNK_BYTES, allowance_left))
                if not chunk:
                    break
                streamed += len(chunk)
                bytes_received += len(chunk)
                if bytes_received - charged_so_far >= CHARGE_FLUSH_BYTES:
                    flush_charge()
                hasher.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        flush_charge()

        if declared_length is not None and streamed != declared_length:
            raise TransferRejectedError(
                f"interrupted transfer: received {streamed} B of declared {declared_length} B"
            )
        if expected_bytes is not None and streamed != expected_bytes:
            raise TransferRejectedError(
                f"interrupted transfer: received {streamed} B of expected {expected_bytes} B"
            )

        os.replace(tmp_dest, dest)
        _fsync_dir(dest.parent)
        payload_sha256 = hasher.hexdigest()
        outcome = "ok"
        totals = _record_attempt_end(
            state_dir,
            reservation_id,
            bytes_received,
            overrun_bytes,
            outcome,
            uncertain=False,
            auto_reconcile=auto_reconcile,
            final_url=final_url,
            redirects=redirects,
            range_used=range_header,
            payload_sha256=payload_sha256,
        )
        return DownloadResult(
            reservation_id=reservation_id,
            bytes_received=bytes_received,
            overrun_bytes=overrun_bytes,
            status="ok",
            sha256=payload_sha256,
            final_url=None if is_opaque else final_url,
            redirects=redirects,
            range_used=range_header,
            totals=totals,
        )
    except (QuotaExceededError, TransferRejectedError) as exc:
        flush_charge()
        outcome = f"rejected: {exc}"
        uncertain = False
        _record_attempt_end(
            state_dir,
            reservation_id,
            bytes_received,
            overrun_bytes,
            outcome,
            uncertain=uncertain,
            auto_reconcile=False,
            final_url=final_url,
            redirects=redirects,
            range_used=range_header,
            payload_sha256=None,
        )
        if is_opaque:
            raise type(exc)(f"opaque transfer rejected ({type(exc).__name__})") from None
        raise
    except (OSError, http.client.HTTPException) as exc:
        if isinstance(exc, http.client.IncompleteRead) and exc.partial:
            bytes_received += len(exc.partial)
        flush_charge()
        outcome = f"transport_error: {exc}"
        uncertain = True
        _record_attempt_end(
            state_dir,
            reservation_id,
            bytes_received,
            overrun_bytes,
            outcome,
            uncertain=uncertain,
            auto_reconcile=False,
            final_url=final_url,
            redirects=redirects,
            range_used=range_header,
            payload_sha256=None,
        )
        if is_opaque:
            raise TransferRejectedError("opaque transport_error") from None
        raise TransferRejectedError(outcome) from exc
    finally:
        if resp is not None:
            resp.close()
        if conn is not None:
            conn.close()
        if tmp_dest.exists():
            tmp_dest.unlink()


def release_reconcile(
    reservation_id: str,
    *,
    actual_bytes: int | None = None,
    uncertain: bool = False,
    confirm_actual_evidence: str = "",
    note: str = "",
    state_dir: Path = DEFAULT_STATE_DIR,
) -> dict:
    if actual_bytes is not None and (isinstance(actual_bytes, bool) or actual_bytes < 0):
        raise ValueError(f"actual_bytes must be non-negative int, got {actual_bytes!r}")

    with _locked_state(state_dir):
        ledger = _validate_and_load_unlocked(state_dir)
        if reservation_id not in ledger["reservations"]:
            raise LedgerError(f"unknown reservation id: {reservation_id}")
        res = ledger["reservations"][reservation_id]
        if res["status"] == "released":
            raise LedgerError(f"reservation {reservation_id!r} is already released")

        if uncertain:
            res["status"] = "uncertain"
            res["in_flight"] = False
            res["events"].append({"ts": _utc_now(), "outcome": "marked_uncertain", "note": note})
            _save_unlocked(state_dir, ledger)
            return {"reservation_id": reservation_id, "status": "uncertain", "totals": _ledger_totals(ledger)}

        is_ambiguous = res["status"] == "uncertain" or bool(res.get("in_flight"))
        override_used = False
        if actual_bytes is not None:
            if actual_bytes < res["charged_bytes"]:
                raise QuotaExceededError(
                    f"refusing to refund already-charged bytes: actual_bytes ({actual_bytes}) "
                    f"< charged_bytes ({res['charged_bytes']})"
                )
            if is_ambiguous and actual_bytes < res["max_bytes"]:
                if not confirm_actual_evidence.strip():
                    raise QuotaExceededError(
                        f"reservation {reservation_id!r} has uncertain/in_flight wire bytes; refusing release "
                        f"below max_bytes ({actual_bytes} < {res['max_bytes']}) without --confirm-actual-evidence"
                    )
                override_used = True
            if actual_bytes > res["max_bytes"] + res["overrun_bytes"]:
                extra_overrun = actual_bytes - (res["max_bytes"] + res["overrun_bytes"])
                res["overrun_bytes"] += extra_overrun
            delta = actual_bytes - res["charged_bytes"]
            res["charged_bytes"] = actual_bytes
            ledger["spent_bytes"] += delta
        elif is_ambiguous:
            raise QuotaExceededError(
                f"reservation {reservation_id!r} has uncertain wire bytes; provide --actual-bytes "
                f"({res['max_bytes']} to charge full hold, or smaller with --confirm-actual-evidence)"
            )

        res["in_flight"] = False
        res["status"] = "released"
        res["released_utc"] = _utc_now()
        event: dict = {
            "ts": _utc_now(),
            "outcome": "released",
            "final_charged_bytes": res["charged_bytes"],
            "note": note,
        }
        if override_used:
            event["evidence_override"] = True
            if not res["opaque"]:
                event["confirm_actual_evidence"] = confirm_actual_evidence.strip()
        res["events"].append(event)
        _save_unlocked(state_dir, ledger)
        return {"reservation_id": reservation_id, "status": "released", "totals": _ledger_totals(ledger)}


def build_report(state_dir: Path = DEFAULT_STATE_DIR) -> dict:
    with _locked_state(state_dir):
        ledger = _validate_and_load_unlocked(state_dir)
        totals = _ledger_totals(ledger)
        items = []
        for res in ledger["reservations"].values():
            item: dict = {
                "id": res["id"],
                "label": res["label"],
                "opaque": res["opaque"],
                "status": res["status"],
                "in_flight": res.get("in_flight", False),
                "max_bytes": res["max_bytes"],
                "charged_bytes": res["charged_bytes"],
                "held_bytes": _reservation_hold_bytes(res),
                "overrun_bytes": res["overrun_bytes"],
                "attempts": res["attempts"],
            }
            if not res["opaque"]:
                item["local_paths"] = res["local_paths"]
            items.append(item)
        return {
            **totals,
            "ceiling_gb": totals["ceiling_bytes"] / 1e9,
            "spent_gb": totals["spent_bytes"] / 1e9,
            "reserved_gb": totals["reserved_bytes"] / 1e9,
            "remaining_gb": totals["remaining_bytes"] / 1e9,
            "disk_usage_gb": totals["disk_usage_bytes"] / 1e9,
            "reservations": items,
        }


def _format_report_text(rep: dict) -> str:
    lines = [
        "Download Ledger Report (decimal GB = 10^9 B)",
        f"  ceiling:   {rep['ceiling_bytes']:,} B ({rep['ceiling_gb']:.3f} GB)",
        f"  spent:     {rep['spent_bytes']:,} B ({rep['spent_gb']:.3f} GB)",
        f"  reserved:  {rep['reserved_bytes']:,} B ({rep['reserved_gb']:.3f} GB)",
        f"  remaining: {rep['remaining_bytes']:,} B ({rep['remaining_gb']:.3f} GB)",
        f"  disk use:  {rep['disk_usage_bytes']:,} B ({rep['disk_usage_gb']:.3f} GB)",
        f"  reservations: active={rep['active_reservations']} uncertain={rep['uncertain_reservations']} released={rep['released_reservations']} (seq={rep['seq']})",
    ]
    for item in rep["reservations"]:
        tag = " [opaque]" if item["opaque"] else ""
        lines.append(
            f"    - {item['id']} ({item['label']}){tag}: status={item['status']} "
            f"charged={item['charged_bytes']:,} held={item['held_bytes']:,} max={item['max_bytes']:,} attempts={item['attempts']}"
        )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Durable 100 GB download coordinator")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--ceiling-bytes", type=int, default=DEFAULT_CEILING_BYTES)
    p_init.add_argument("--json", action="store_true")

    p_status = sub.add_parser("status")
    p_status.add_argument("--json", action="store_true")

    p_res = sub.add_parser("reserve")
    p_res.add_argument("--label", required=True)
    p_res.add_argument("--max-bytes", type=int, required=True)
    p_res.add_argument("--opaque", action="store_true")
    p_res.add_argument("--id", dest="reservation_id")
    p_res.add_argument("--json", action="store_true")

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--reservation-id", required=True)
    p_dl.add_argument("--url", required=True)
    p_dl.add_argument("--dest", type=Path, required=True)
    p_dl.add_argument("--range-start", type=int)
    p_dl.add_argument("--range-end", type=int)
    p_dl.add_argument("--auto-reconcile", action="store_true")
    p_dl.add_argument("--no-head-fallback", action="store_true")
    p_dl.add_argument("--json", action="store_true")

    p_rel = sub.add_parser("release-reconcile")
    p_rel.add_argument("--reservation-id", required=True)
    p_rel.add_argument("--actual-bytes", type=int)
    p_rel.add_argument("--uncertain", action="store_true")
    p_rel.add_argument("--confirm-actual-evidence", default="")
    p_rel.add_argument("--note", default="")
    p_rel.add_argument("--json", action="store_true")

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--json", action="store_true")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.cmd == "init":
            out = init_ledger(args.state_dir, args.ceiling_bytes)
        elif args.cmd == "status":
            out = get_status(args.state_dir)
        elif args.cmd == "reserve":
            out = reserve(
                args.label,
                args.max_bytes,
                opaque=args.opaque,
                reservation_id=args.reservation_id,
                state_dir=args.state_dir,
            )
        elif args.cmd == "download":
            res = download(
                args.reservation_id,
                args.url,
                args.dest,
                range_start=args.range_start,
                range_end=args.range_end,
                auto_reconcile=args.auto_reconcile,
                allow_head_fallback=not args.no_head_fallback,
                state_dir=args.state_dir,
            )
            out = dataclasses.asdict(res)
        elif args.cmd == "release-reconcile":
            out = release_reconcile(
                args.reservation_id,
                actual_bytes=args.actual_bytes,
                uncertain=args.uncertain,
                confirm_actual_evidence=args.confirm_actual_evidence,
                note=args.note,
                state_dir=args.state_dir,
            )
        elif args.cmd == "report":
            out = build_report(args.state_dir)
            if not args.json:
                print(_format_report_text(out))
                return 0
        else:
            raise ValueError(f"unknown command: {args.cmd}")
    except (LedgerError, QuotaExceededError, TransferRejectedError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
