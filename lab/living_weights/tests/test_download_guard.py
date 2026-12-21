#!/usr/bin/env python3
"""Offline pytest suite for download_guard.py using a local loopback HTTP mock."""

from __future__ import annotations

import hashlib
import http.server
import json
import multiprocessing
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_guard as dg  # noqa: E402

PAYLOAD_1000 = bytes((i * 37) % 256 for i in range(1000))


class MockHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_headers_only(self, status: int, headers: dict[str, str]) -> None:
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Connection", "close")
        self.end_headers()

    def do_HEAD(self) -> None:
        if self.path == "/exact":
            self._send_headers_only(
                200,
                {"Content-Length": str(len(PAYLOAD_1000)), "Accept-Ranges": "bytes"},
            )
        elif self.path == "/no-head":
            self._send_headers_only(405, {})
        elif self.path == "/redirect-1":
            self._send_headers_only(302, {"Location": "/redirect-2"})
        elif self.path == "/redirect-2":
            self._send_headers_only(301, {"Location": "/exact"})
        elif self.path == "/redirect-loop":
            self._send_headers_only(302, {"Location": "/redirect-loop"})
        elif self.path.startswith("/redirect-chain/"):
            n = int(self.path.rsplit("/", 1)[1])
            nxt = f"/redirect-chain/{n + 1}" if n < 8 else "/exact"
            self._send_headers_only(302, {"Location": nxt})
        elif self.path == "/ignore-range":
            self._send_headers_only(
                200,
                {"Content-Length": str(len(PAYLOAD_1000)), "Accept-Ranges": "bytes"},
            )
        elif self.path == "/lying-length":
            self._send_headers_only(200, {"Content-Length": "100"})
        elif self.path == "/chunked-overflow":
            self._send_headers_only(200, {"Transfer-Encoding": "chunked"})
        elif self.path == "/chunked-exact":
            self._send_headers_only(200, {"Transfer-Encoding": "chunked"})
        elif self.path == "/gzip":
            self._send_headers_only(200, {"Content-Length": "10", "Content-Encoding": "gzip"})
        elif self.path == "/no-head-huge":
            self._send_headers_only(405, {})
        elif self.path == "/short-range":
            self._send_headers_only(
                200,
                {"Content-Length": str(len(PAYLOAD_1000)), "Accept-Ranges": "bytes"},
            )
        elif self.path == "/truncated":
            self._send_headers_only(200, {"Content-Length": "500"})
        elif self.path == "/drop-midstream":
            self._send_headers_only(200, {"Content-Length": "1000"})
        else:
            self._send_headers_only(404, {})

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
        self.wfile.write(data + b"\r\n")

    def do_GET(self) -> None:
        rng = self.headers.get("Range")
        if self.path == "/redirect-1":
            self._send_headers_only(302, {"Location": "/redirect-2"})
            return
        if self.path == "/redirect-2":
            self._send_headers_only(301, {"Location": "/exact"})
            return
        if self.path == "/redirect-loop":
            self._send_headers_only(302, {"Location": "/redirect-loop"})
            return
        if self.path == "/exact":
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[6:].split("-", 1)
                start = int(start_s)
                end = int(end_s) if end_s else len(PAYLOAD_1000) - 1
                body = PAYLOAD_1000[start : end + 1]
                self._send_headers_only(
                    206,
                    {
                        "Content-Length": str(len(body)),
                        "Content-Range": f"bytes {start}-{end}/{len(PAYLOAD_1000)}",
                        "Accept-Ranges": "bytes",
                    },
                )
                self.wfile.write(body)
                return
            self._send_headers_only(
                200,
                {"Content-Length": str(len(PAYLOAD_1000)), "Accept-Ranges": "bytes"},
            )
            self.wfile.write(PAYLOAD_1000)
        elif self.path == "/no-head":
            if rng == "bytes=0-0":
                self._send_headers_only(
                    206,
                    {"Content-Length": "1", "Content-Range": f"bytes 0-0/{len(PAYLOAD_1000)}"},
                )
                self.wfile.write(PAYLOAD_1000[:1])
                return
            self._send_headers_only(200, {"Content-Length": str(len(PAYLOAD_1000))})
            self.wfile.write(PAYLOAD_1000)
        elif self.path == "/ignore-range":
            # Ignores Range header and returns full 200 OK body.
            self._send_headers_only(200, {"Content-Length": str(len(PAYLOAD_1000))})
            self.wfile.write(PAYLOAD_1000)
        elif self.path == "/lying-length":
            # HEAD lied (100), GET declares 1000.
            self._send_headers_only(200, {"Content-Length": str(len(PAYLOAD_1000))})
            self.wfile.write(PAYLOAD_1000)
        elif self.path == "/chunked-overflow":
            self._send_headers_only(200, {"Transfer-Encoding": "chunked"})
            self._write_chunk(b"a" * 100)
            self._write_chunk(b"b" * 50)
            self.wfile.write(b"0\r\n\r\n")
        elif self.path == "/chunked-exact":
            self._send_headers_only(200, {"Transfer-Encoding": "chunked"})
            self._write_chunk(b"c" * 60)
            self._write_chunk(b"d" * 40)
            self.wfile.write(b"0\r\n\r\n")
        elif self.path == "/no-head-huge":
            if rng == "bytes=0-0":
                self._send_headers_only(
                    206,
                    {"Content-Length": "1", "Content-Range": "bytes 0-0/999999"},
                )
                self.wfile.write(b"Q")
                return
            self._send_headers_only(200, {"Content-Length": "999999"})
        elif self.path == "/short-range":
            self._send_headers_only(
                206,
                {"Content-Length": "50", "Content-Range": f"bytes 0-49/{len(PAYLOAD_1000)}"},
            )
            self.wfile.write(PAYLOAD_1000[:50])
        elif self.path == "/gzip":
            self._send_headers_only(200, {"Content-Length": "10", "Content-Encoding": "gzip"})
            self.wfile.write(b"0" * 10)
        elif self.path == "/no-head-huge":
            self._send_headers_only(405, {})
        elif self.path == "/short-range":
            self._send_headers_only(
                200,
                {"Content-Length": str(len(PAYLOAD_1000)), "Accept-Ranges": "bytes"},
            )
        elif self.path == "/truncated":
            self._send_headers_only(200, {"Content-Length": "500"})
            self.wfile.write(b"x" * 200)
            self.wfile.flush()
        elif self.path == "/drop-midstream":
            self._send_headers_only(200, {"Content-Length": "1000"})
            self.wfile.write(b"z" * 123)
            self.wfile.flush()
            self.connection.close()
        else:
            self._send_headers_only(404, {})


@pytest.fixture()
def mock_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _proc_reserve(state_dir: str, idx: int, size: int, queue: multiprocessing.Queue) -> None:
    try:
        dg.reserve(f"worker-{idx}", size, reservation_id=f"proc-{idx}", state_dir=Path(state_dir))
        queue.put("ok")
    except dg.QuotaExceededError:
        queue.put("rejected")


def test_exact_limit_accepts_and_one_byte_overflow_rejects(tmp_path: Path) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=100_000_000_000)
    dg.reserve("a", 60_000_000_000, reservation_id="r1", state_dir=tmp_path)
    dg.reserve("b", 40_000_000_000, reservation_id="r2", state_dir=tmp_path)
    status = dg.get_status(tmp_path)
    assert status["reserved_bytes"] == 100_000_000_000
    assert status["remaining_bytes"] == 0

    with pytest.raises(dg.QuotaExceededError):
        dg.reserve("overflow", 1, reservation_id="r3", state_dir=tmp_path)


def test_one_byte_overflow_on_partial_ceiling(tmp_path: Path) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=100_000_000_000)
    with pytest.raises(dg.QuotaExceededError):
        dg.reserve("too-big", 100_000_000_001, state_dir=tmp_path)
    assert dg.get_status(tmp_path)["reserved_bytes"] == 0


def test_uninitialized_and_reinit_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(dg.LedgerError):
        dg.get_status(tmp_path)
    with pytest.raises(dg.LedgerError):
        dg.reserve("nope", 10, state_dir=tmp_path)

    dg.init_ledger(tmp_path, ceiling_bytes=1000)
    with pytest.raises(dg.LedgerError):
        dg.init_ledger(tmp_path, ceiling_bytes=1000)


@pytest.mark.parametrize("victim", [dg.LEDGER_FILENAME, dg.SEAL_FILENAME, dg.SENTINEL_FILENAME])
def test_missing_state_file_fails_closed(tmp_path: Path, victim: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=1000)
    (tmp_path / victim).unlink()
    with pytest.raises(dg.LedgerError):
        dg.get_status(tmp_path)
    with pytest.raises(dg.LedgerError):
        dg.reserve("blocked", 10, state_dir=tmp_path)


def test_tampered_ledger_fails_closed(tmp_path: Path) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=1000)
    dg.reserve("ok", 100, reservation_id="r1", state_dir=tmp_path)
    ledger_path = tmp_path / dg.LEDGER_FILENAME
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    data["ceiling_bytes"] = 999_999
    ledger_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(dg.LedgerError):
        dg.get_status(tmp_path)
    with pytest.raises(dg.LedgerError):
        dg.reserve("blocked", 10, state_dir=tmp_path)


def test_concurrent_thread_reservations_respect_ceiling(tmp_path: Path) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=1000)
    results: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(10)

    def worker(i: int) -> None:
        barrier.wait()
        try:
            dg.reserve(f"t-{i}", 300, reservation_id=f"t-{i}", state_dir=tmp_path)
            outcome = "ok"
        except dg.QuotaExceededError:
            outcome = "rejected"
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results.count("ok") == 3
    assert results.count("rejected") == 7
    assert dg.get_status(tmp_path)["reserved_bytes"] == 900


def test_concurrent_process_reservations_respect_ceiling(tmp_path: Path) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=1000)
    ctx = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue = ctx.Queue()
    procs = [ctx.Process(target=_proc_reserve, args=(str(tmp_path), i, 400, queue)) for i in range(6)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=10)
    outcomes = [queue.get(timeout=5) for _ in procs]

    assert outcomes.count("ok") == 2
    assert outcomes.count("rejected") == 4
    assert dg.get_status(tmp_path)["reserved_bytes"] == 800


def test_server_ignoring_range_aborts_with_zero_payload(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=500)
    dg.reserve("rng", 200, reservation_id="r1", state_dir=tmp_path)
    dest = tmp_path / "slice.bin"

    with pytest.raises(dg.TransferRejectedError, match="ignored Range"):
        dg.download("r1", f"{mock_server}/ignore-range", dest, range_start=0, range_end=99, state_dir=tmp_path)
    assert not dest.exists()
    assert dg.get_status(tmp_path)["spent_bytes"] == 0


def test_lying_content_length_rejected_before_payload(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=500)
    dg.reserve("lie", 200, reservation_id="r1", state_dir=tmp_path)
    dest = tmp_path / "lie.bin"

    with pytest.raises(dg.QuotaExceededError, match="GET Content-Length"):
        dg.download("r1", f"{mock_server}/lying-length", dest, state_dir=tmp_path)
    assert not dest.exists()
    assert dg.get_status(tmp_path)["spent_bytes"] == 0


def test_chunked_overflow_aborts_at_cap_and_exact_succeeds(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=500)
    dg.reserve("exact", 100, reservation_id="r-ok", state_dir=tmp_path)
    res = dg.download("r-ok", f"{mock_server}/chunked-exact", tmp_path / "ok.bin", state_dir=tmp_path)
    assert res.bytes_received == 100
    assert dg.get_status(tmp_path)["spent_bytes"] == 100

    dg.reserve("over", 100, reservation_id="r-over", state_dir=tmp_path)
    dest = tmp_path / "over.bin"
    with pytest.raises(dg.QuotaExceededError, match="exceeded reserved byte cap"):
        dg.download("r-over", f"{mock_server}/chunked-overflow", dest, state_dir=tmp_path)
    assert not dest.exists()
    totals = dg.get_status(tmp_path)
    assert totals["spent_bytes"] == 201  # 100 exact + 100 read + 1 overflow detection byte


def test_redirects_followed_and_loop_or_deep_chain_rejected(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=5000)
    dg.reserve("redir", 1000, reservation_id="r1", state_dir=tmp_path)
    dest = tmp_path / "redir.bin"
    res = dg.download("r1", f"{mock_server}/redirect-1", dest, state_dir=tmp_path)
    assert res.redirects == 2
    assert res.sha256 == hashlib.sha256(PAYLOAD_1000).hexdigest()
    assert dest.read_bytes() == PAYLOAD_1000

    dg.reserve("loop", 1000, reservation_id="r2", state_dir=tmp_path)
    with pytest.raises(dg.TransferRejectedError, match="redirect loop"):
        dg.download("r2", f"{mock_server}/redirect-loop", tmp_path / "loop.bin", state_dir=tmp_path)

    dg.reserve("deep", 1000, reservation_id="r3", state_dir=tmp_path)
    with pytest.raises(dg.TransferRejectedError, match="redirect limit"):
        dg.download("r3", f"{mock_server}/redirect-chain/0", tmp_path / "deep.bin", state_dir=tmp_path)


def test_gzip_encoding_rejected(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=500)
    dg.reserve("gz", 100, reservation_id="r1", state_dir=tmp_path)
    with pytest.raises(dg.TransferRejectedError, match="Content-Encoding"):
        dg.download("r1", f"{mock_server}/gzip", tmp_path / "gz.bin", state_dir=tmp_path)
    assert dg.get_status(tmp_path)["spent_bytes"] == 0


def test_head_405_fallback_charges_probe_byte(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=2000)
    dg.reserve("nh", 1001, reservation_id="r1", state_dir=tmp_path)
    dest = tmp_path / "nh.bin"
    res = dg.download("r1", f"{mock_server}/no-head", dest, state_dir=tmp_path)
    assert res.bytes_received == 1001  # 1 probe byte + 1000 payload bytes
    assert dest.read_bytes() == PAYLOAD_1000
    assert dg.get_status(tmp_path)["spent_bytes"] == 1001


def test_interrupted_and_truncated_transfers_charge_received_bytes(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=5000)
    dg.reserve("trunc", 1000, reservation_id="r1", state_dir=tmp_path)
    with pytest.raises(dg.TransferRejectedError, match="interrupted|transport_error"):
        dg.download("r1", f"{mock_server}/truncated", tmp_path / "trunc.bin", state_dir=tmp_path)
    assert dg.get_status(tmp_path)["spent_bytes"] == 200

    dg.reserve("drop", 1000, reservation_id="r2", state_dir=tmp_path)
    with pytest.raises(dg.TransferRejectedError, match="interrupted|transport_error"):
        dg.download("r2", f"{mock_server}/drop-midstream", tmp_path / "drop.bin", state_dir=tmp_path)
    assert dg.get_status(tmp_path)["spent_bytes"] == 323
    # Full remaining allowance stays held if uncertain; cannot refund charged bytes.
    with pytest.raises(dg.QuotaExceededError):
        dg.release_reconcile("r1", actual_bytes=0, state_dir=tmp_path)


def test_retries_charge_duplicate_bytes_and_delete_never_refunds(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=5000)
    dg.reserve("retry", 2500, reservation_id="r1", state_dir=tmp_path)
    dest = tmp_path / "file.bin"
    dg.download("r1", f"{mock_server}/exact", dest, state_dir=tmp_path)
    dg.download("r1", f"{mock_server}/exact", dest, state_dir=tmp_path)
    status = dg.get_status(tmp_path)
    assert status["spent_bytes"] == 2000
    assert status["disk_usage_bytes"] == 1000

    dest.unlink()
    status_after_del = dg.get_status(tmp_path)
    assert status_after_del["spent_bytes"] == 2000
    assert status_after_del["disk_usage_bytes"] == 0

    # Retrying a third time exceeds remaining 500 B in reservation r1.
    with pytest.raises(dg.QuotaExceededError):
        dg.download("r1", f"{mock_server}/exact", dest, state_dir=tmp_path)


def test_uncertain_release_retains_full_reservation(tmp_path: Path) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=1000)
    dg.reserve("unc", 600, reservation_id="r1", state_dir=tmp_path)
    dg.release_reconcile("r1", uncertain=True, note="network cut before confirm", state_dir=tmp_path)
    status = dg.get_status(tmp_path)
    assert status["reserved_bytes"] == 600
    assert status["uncertain_held_bytes"] == 600
    assert status["remaining_bytes"] == 400
    with pytest.raises(dg.QuotaExceededError):
        dg.reserve("too-big", 401, state_dir=tmp_path)
    with pytest.raises(dg.QuotaExceededError):
        dg.release_reconcile("r1", state_dir=tmp_path)


def test_opaque_reservation_hides_url_path_and_sha_from_ledger_and_report(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=5000)
    dg.reserve("blind-eval-slot-1", 1000, opaque=True, reservation_id="blind-1", state_dir=tmp_path)
    secret_dest = tmp_path / "secret_model_name_xyz.bin"
    res = dg.download("blind-1", f"{mock_server}/exact", secret_dest, auto_reconcile=True, state_dir=tmp_path)
    assert res.bytes_received == 1000
    expected_sha = hashlib.sha256(PAYLOAD_1000).hexdigest()
    assert res.sha256 == expected_sha

    raw_ledger = (tmp_path / dg.LEDGER_FILENAME).read_text(encoding="utf-8")
    raw_report = json.dumps(dg.build_report(tmp_path))
    for blob in (raw_ledger, raw_report):
        assert "/exact" not in blob
        assert "127.0.0.1" not in blob
        assert "secret_model_name_xyz" not in blob
        assert expected_sha not in blob
        assert "blind-eval-slot-1" in blob


def test_concurrent_thread_downloads_charge_all_bytes(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=10_000)
    errors: list[Exception] = []
    lock = threading.Lock()

    def worker(i: int) -> None:
        try:
            dg.reserve(f"dl-{i}", 1000, reservation_id=f"dl-{i}", state_dir=tmp_path)
            dg.download(f"dl-{i}", f"{mock_server}/exact", tmp_path / f"f{i}.bin", auto_reconcile=True, state_dir=tmp_path)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    status = dg.get_status(tmp_path)
    assert status["spent_bytes"] == 6000
    assert status["reserved_bytes"] == 0
    assert status["disk_usage_bytes"] == 6000


def test_opaque_rejection_strips_url_from_ledger(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=500)
    dg.reserve("blind-err", 100, opaque=True, reservation_id="blind-e1", state_dir=tmp_path)
    with pytest.raises(dg.TransferRejectedError):
        dg.download("blind-e1", f"{mock_server}/redirect-loop", tmp_path / "secret.bin", state_dir=tmp_path)
    raw_ledger = (tmp_path / dg.LEDGER_FILENAME).read_text(encoding="utf-8")
    assert "127.0.0.1" not in raw_ledger
    assert "redirect-loop" not in raw_ledger
    assert "secret.bin" not in raw_ledger


def test_verifier_redteam_regressions(tmp_path: Path, mock_server: str) -> None:
    dg.init_ledger(tmp_path, ceiling_bytes=10_000)

    # 1. Uncertain hold cannot be bypassed with actual_bytes=0 without audited evidence.
    dg.reserve("unc-hold", 4000, reservation_id="u1", state_dir=tmp_path)
    dg.release_reconcile("u1", uncertain=True, state_dir=tmp_path)
    with pytest.raises(dg.QuotaExceededError, match="confirm-actual-evidence"):
        dg.release_reconcile("u1", actual_bytes=0, state_dir=tmp_path)
    assert dg.get_status(tmp_path)["reserved_bytes"] == 4000
    # Charging the full max_bytes releases without needing override evidence.
    dg.release_reconcile("u1", actual_bytes=4000, state_dir=tmp_path)
    assert dg.get_status(tmp_path)["spent_bytes"] == 4000
    assert dg.get_status(tmp_path)["reserved_bytes"] == 0

    # Explicit override with evidence is allowed and audited.
    dg.reserve("unc-ovr", 1000, reservation_id="u2", state_dir=tmp_path)
    dg.release_reconcile("u2", uncertain=True, state_dir=tmp_path)
    dg.release_reconcile("u2", actual_bytes=0, confirm_actual_evidence="tcpdump verified 0 B", state_dir=tmp_path)
    ev = json.loads((tmp_path / dg.LEDGER_FILENAME).read_text())["reservations"]["u2"]["events"][-1]
    assert ev["evidence_override"] is True

    # 2. Rejected 405 Range=0-0 fallback probe still charges the 1 received byte.
    dg.reserve("probe-fail", 100, reservation_id="p1", state_dir=tmp_path)
    for _ in range(3):
        with pytest.raises(dg.QuotaExceededError, match="probe total"):
            dg.download("p1", f"{mock_server}/no-head-huge", tmp_path / "p.bin", state_dir=tmp_path)
    assert dg.get_status(tmp_path)["spent_bytes"] == 4003

    # 3. Shorter 206 Content-Range slice than requested range_end is rejected.
    dg.reserve("short-206", 200, reservation_id="s1", state_dir=tmp_path)
    with pytest.raises(dg.TransferRejectedError, match="Content-Range end"):
        dg.download("s1", f"{mock_server}/short-range", tmp_path / "s.bin", range_start=0, range_end=99, state_dir=tmp_path)

    # 4. Opaque CLI stdout & stderr do not leak the URL.
    script = str(Path(dg.__file__).resolve())
    r = subprocess.run(
        [sys.executable, script, "--state-dir", str(tmp_path), "reserve", "--label", "b-cli", "--max-bytes", "1000", "--opaque", "--id", "b-cli"],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0
    r_dl = subprocess.run(
        [sys.executable, script, "--state-dir", str(tmp_path), "download", "--reservation-id", "b-cli", "--url", f"{mock_server}/exact", "--dest", str(tmp_path / "secret_cli.bin"), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert r_dl.returncode == 0
    assert "127.0.0.1" not in r_dl.stdout
    assert "/exact" not in r_dl.stdout
    assert json.loads(r_dl.stdout)["final_url"] is None


def test_cli_roundtrip_and_restart_persistence(tmp_path: Path, mock_server: str) -> None:
    state = tmp_path / "state"
    script = str(Path(dg.__file__).resolve())
    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, script, "--state-dir", str(state), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    assert run_cli("init", "--ceiling-bytes", "100000000000").returncode == 0
    r = run_cli("reserve", "--label", "slot", "--max-bytes", "1000", "--id", "cli-1")
    assert r.returncode == 0
    dest = tmp_path / "out.bin"
    r = run_cli("download", "--reservation-id", "cli-1", "--url", f"{mock_server}/exact", "--dest", str(dest))
    assert r.returncode == 0
    r = run_cli("release-reconcile", "--reservation-id", "cli-1")
    assert r.returncode == 0
    rep = run_cli("report", "--json")
    assert rep.returncode == 0
    payload = json.loads(rep.stdout)
    assert payload["spent_bytes"] == 1000
    assert payload["reserved_bytes"] == 0
    assert payload["remaining_bytes"] == 99_999_999_000
    assert payload["disk_usage_bytes"] == 1000
