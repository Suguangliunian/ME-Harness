"""Unit tests for AllowlistEgressProxy (TCP & Unix socket, IP/port/domain blocking, audit log)."""
from __future__ import annotations

import json
import os
import socket
import tempfile
import unittest
from pathlib import Path

from funcad_sandbox.egress_proxy import AllowlistEgressProxy


def _send_tcp(port: int, payload: bytes) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(payload)
        return s.recv(4096).decode("latin1", errors="replace")


class EgressProxyTests(unittest.TestCase):
    def test_blocks_disallowed_domain_ip_localhost_port_and_logs_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit_log = Path(tmp) / "egress.jsonl"
            with AllowlistEgressProxy(
                allowed_domains=["api.openai.com"],
                allowed_ports=[443],
                audit_log=audit_log,
                role="test_gen",
                run_id="egress_test",
                listen_host="127.0.0.1",
                listen_port=0,
            ) as proxy:
                cases = [
                    (b"CONNECT fcapp.run:443 HTTP/1.1\r\nHost: fcapp.run:443\r\n\r\n", "domain_not_allowed"),
                    (b"CONNECT 1.1.1.1:443 HTTP/1.1\r\nHost: 1.1.1.1:443\r\n\r\n", "ip_literal_blocked"),
                    (b"CONNECT 169.254.169.254:443 HTTP/1.1\r\nHost: 169.254.169.254:443\r\n\r\n", "ip_literal_blocked"),
                    (b"CONNECT localhost:443 HTTP/1.1\r\nHost: localhost:443\r\n\r\n", "domain_not_allowed"),
                    (b"CONNECT api.openai.com:80 HTTP/1.1\r\nHost: api.openai.com:80\r\n\r\n", "port_not_allowed"),
                    (b"GET http://api.openai.com:443/v1/models HTTP/1.1\r\nHost: api.openai.com\r\n\r\n", "connect_required"),
                ]
                for req, expected_reason in cases:
                    resp = _send_tcp(proxy.bind_port, req)
                    self.assertIn("403", resp.splitlines()[0], f"Expected 403 for {req!r}, got {resp!r}")
                    self.assertIn(expected_reason, resp)

            lines = [json.loads(ln) for ln in audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 6)
            self.assertTrue(all(row["allowed"] is False and row["status"] == 403 for row in lines))

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and os.name == "posix", "POSIX Unix socket test")
    def test_unix_socket_mode_blocks_disallowed_domain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = Path(tmp) / "egress.sock"
            audit_log = Path(tmp) / "egress_unix.jsonl"
            with AllowlistEgressProxy(
                allowed_domains=["api.openai.com"],
                allowed_ports=[443],
                audit_log=audit_log,
                role="test_bwrap",
                run_id="egress_unix",
                unix_socket=sock_path,
            ):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(5)
                    s.connect(str(sock_path))
                    s.sendall(b"CONNECT fcapp.run:443 HTTP/1.1\r\nHost: fcapp.run:443\r\n\r\n")
                    resp = s.recv(4096).decode("latin1", errors="replace")
                self.assertIn("403", resp.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
