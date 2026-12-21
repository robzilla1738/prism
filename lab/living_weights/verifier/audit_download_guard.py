"""Independent adversarial red-team audit of lab/living_weights/download_guard.py.

Uses only temporary state directories and localhost mock HTTP servers.
Never touches /Users/rcourson/Documents/Vibe/Prism/.living-weights-state/.
"""

from __future__ import annotations

import http.server
import io
import json
import shutil
import sys
import tempfile
import threading
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

LW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LW_DIR))
import download_guard as dg  # noqa: E402


class _AdversarialHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        return

    def do_HEAD(self) -> None:
        if self.path == "/probe-leak":
            self.send_response(405)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if self.path == "/opaque-secret-model-xyz":
            self.send_response(200)
            self.send_header("Content-Length", "16")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if self.path == "/oversized-body":
            self.send_response(200)
            self.send_header("Content-Length", "10")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/probe-leak":
            # Sends 1 byte for bytes=0-0 probe while claiming total length 10000.
            self.send_response(206)
            self.send_header("Content-Range", "bytes 0-0/10000")
            self.send_header("Content-Length", "1")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"X")
            return
        if self.path == "/opaque-secret-model-xyz":
            self.send_response(200)
            self.send_header("Content-Length", "16")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"0123456789ABCDEF")
            return
        if self.path == "/drop-mid-stream":
            self.send_response(200)
            self.send_header("Content-Length", "5000000")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"A" * 2048)
            self.wfile.flush()
            self.connection.close()
            return
        self.send_response(404)
        self.end_headers()


def _start_server() -> tuple[http.server.ThreadingHTTPServer, str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AdversarialHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}"


def run_audit() -> dict:
    srv, base_url = _start_server()
    findings: dict[str, dict] = {}
    try:
        # Attack 1: Uncharged 1-byte Range fallback probe when total > remaining_hold.
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "state"
            dg.init_ledger(sd, ceiling_bytes=100)
            res = dg.reserve("probe_attack", 50, state_dir=sd)
            rid = res["reservation_id"]
            rejected = False
            for _ in range(3):
                try:
                    dg.download(rid, f"{base_url}/probe-leak", Path(tmp) / "out.bin", state_dir=sd)
                except dg.QuotaExceededError:
                    rejected = True
            st = dg.get_status(sd)
            findings["uncharged_fallback_probe_bytes"] = {
                "exploited": rejected and st["spent_bytes"] == 0,
                "severity": "MEDIUM",
                "detail": f"3 rejected 206 Range=0-0 probes actually sent 3 payload bytes, ledger charged {st['spent_bytes']} B",
            }

        # Attack 2: Uncertain reservation released with actual_bytes=0 (releases full hold despite unknown wire bytes).
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "state"
            dg.init_ledger(sd, ceiling_bytes=10_000_000)
            res = dg.reserve("uncertain_attack", 8_000_000, state_dir=sd)
            rid = res["reservation_id"]
            dg.release_reconcile(rid, uncertain=True, note="simulated crash/timeout", state_dir=sd)
            before = dg.get_status(sd)
            released = False
            try:
                dg.release_reconcile(rid, actual_bytes=0, note="zeroed out", state_dir=sd)
                released = True
            except (dg.QuotaExceededError, dg.LedgerError, ValueError):
                released = False
            after = dg.get_status(sd)
            findings["uncertain_released_with_zero_actual_bytes"] = {
                "exploited": released and after["reserved_bytes"] == 0,
                "severity": "HIGH",
                "detail": f"uncertain hold dropped from {before['reserved_bytes']} B to {after['reserved_bytes']} B via actual_bytes=0 without evidence",
            }

        # Attack 3: Opaque reservation URL leak in CLI stdout (DownloadResult.final_url).
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "state"
            dg.init_ledger(sd, ceiling_bytes=1000)
            res = dg.reserve("blind_slot_test", 100, opaque=True, state_dir=sd)
            rid = res["reservation_id"]
            secret_url = f"{base_url}/opaque-secret-model-xyz"
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = dg.main([
                    "--state-dir", str(sd),
                    "download",
                    "--reservation-id", rid,
                    "--url", secret_url,
                    "--dest", str(Path(tmp) / "blind.bin"),
                    "--json",
                ])
            raw_ledger_text = (sd / dg.LEDGER_FILENAME).read_text()
            findings["opaque_url_leak_cli_stdout"] = {
                "exploited": rc == 0 and "opaque-secret-model-xyz" in buf_out.getvalue(),
                "ledger_clean": "opaque-secret-model-xyz" not in raw_ledger_text,
                "severity": "MEDIUM",
                "detail": "final_url is omitted from ledger file (good) but printed verbatim in CLI download --json stdout (leaks blind URL to logs)",
            }

        # Attack 4: Rollback replay of stale (ledger, seal) snapshot resets spent_bytes to 0.
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "state"
            dg.init_ledger(sd, ceiling_bytes=1000)
            snap_dir = Path(tmp) / "snap"
            snap_dir.mkdir()
            shutil.copy2(sd / dg.LEDGER_FILENAME, snap_dir / dg.LEDGER_FILENAME)
            shutil.copy2(sd / dg.SEAL_FILENAME, snap_dir / dg.SEAL_FILENAME)
            res = dg.reserve("spend_all", 1000, state_dir=sd)
            dg.download(res["reservation_id"], f"{base_url}/opaque-secret-model-xyz", Path(tmp) / "a.bin", state_dir=sd)
            spent_before = dg.get_status(sd)["spent_bytes"]
            shutil.copy2(snap_dir / dg.LEDGER_FILENAME, sd / dg.LEDGER_FILENAME)
            shutil.copy2(snap_dir / dg.SEAL_FILENAME, sd / dg.SEAL_FILENAME)
            spent_after = dg.get_status(sd)["spent_bytes"]
            findings["stale_ledger_seal_pair_rollback"] = {
                "exploited": spent_before == 16 and spent_after == 0,
                "severity": "LOW_THREAT_MODEL",
                "detail": f"sentinel does not pin seq; restoring old ledger+seal pair reset spent {spent_before}->{spent_after} (same-host write adversary only)",
            }

        # Attack 5: Verify exact-limit / 1-byte-overflow / single-file tamper FAIL CLOSED properly.
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "state"
            dg.init_ledger(sd, ceiling_bytes=100)
            dg.reserve("exact_100", 100, state_dir=sd)
            overflow_blocked = False
            try:
                dg.reserve("plus_1", 1, state_dir=sd)
            except dg.QuotaExceededError:
                overflow_blocked = True
            lp = sd / dg.LEDGER_FILENAME
            lp.write_text(lp.read_text().replace("100", "200", 1))
            tamper_blocked = False
            try:
                dg.get_status(sd)
            except dg.LedgerError:
                tamper_blocked = True
            findings["core_guards_hold"] = {
                "overflow_blocked": overflow_blocked,
                "single_file_tamper_fail_closed": tamper_blocked,
                "passed": overflow_blocked and tamper_blocked,
            }
    finally:
        srv.shutdown()
        srv.server_close()

    return {"findings": findings}


if __name__ == "__main__":
    out = run_audit()
    out_path = Path(__file__).resolve().parent / "download_guard_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
