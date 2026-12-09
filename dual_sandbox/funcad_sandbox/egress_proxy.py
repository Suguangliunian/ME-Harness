"""Zero-dependency HTTP/HTTPS CONNECT allowlist egress proxy.

Supports both:
  1. TCP listener on a Docker --internal bridge gateway (e.g. 192.168.210.1:0)
  2. Unix domain socket listener (for Pro6000 bwrap + jail.py isolated netns)

Enforces strict domain + port allowlist, blocks raw IP literals, localhost,
private/loopback/link-local/metadata DNS resolutions, optional upstream proxy
chaining (after allowlist enforcement), and structured JSONL audit logging.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import select
import socket
import socketserver
import threading
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_METADATA_NET = ipaddress.ip_network("169.254.0.0/16")


def _is_ip_literal(host: str) -> bool:
    h = host.strip("[]")
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return False


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    if isinstance(ip, ipaddress.IPv4Address) and (ip in _CGNAT_NET or ip in _METADATA_NET):
        return True
    return False


def normalize_host(raw: str) -> str:
    return raw.strip().rstrip(".").lower()


def domain_matches(host: str, allowed_domains: tuple[str, ...]) -> bool:
    h = normalize_host(host)
    if not h or h in ("localhost", "ip6-localhost") or h.endswith((".local", ".internal", ".localhost")):
        return False
    for dom in allowed_domains:
        d = normalize_host(dom)
        if not d:
            continue
        if h == d or h.endswith("." + d):
            return True
    return False


class _ProxyPolicy:
    def __init__(
        self,
        *,
        allowed_domains: list[str] | tuple[str, ...],
        allowed_ports: list[int] | tuple[int, ...] = (443,),
        audit_log: Path | str | None = None,
        role: str = "gen",
        run_id: str = "",
        upstream_proxy: str = "",
        connect_timeout: float = 15.0,
    ):
        self.allowed_domains = tuple(normalize_host(d) for d in allowed_domains if d)
        self.allowed_ports = frozenset(int(p) for p in allowed_ports)
        self.audit_log = Path(audit_log) if audit_log else None
        self.role = role
        self.run_id = run_id
        self.upstream_proxy = (upstream_proxy or "").strip()
        self.connect_timeout = float(connect_timeout)
        self._lock = threading.Lock()
        if self.audit_log is not None:
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)

    def check_target(self, host: str, port: int) -> tuple[bool, str]:
        h = normalize_host(host)
        if not h or any(c.isspace() or c in "@/\\?" for c in h):
            return False, "invalid_host"
        if _is_ip_literal(h):
            return False, "ip_literal_blocked"
        if port not in self.allowed_ports:
            return False, f"port_not_allowed:{port}"
        if not domain_matches(h, self.allowed_domains):
            return False, f"domain_not_allowed:{h}"
        return True, "ok"

    def connect_upstream(self, host: str, port: int) -> tuple[socket.socket | None, str]:
        if self.upstream_proxy:
            parsed = urllib.parse.urlparse(self.upstream_proxy)
            u_host = parsed.hostname
            u_port = parsed.port or 8080
            if not u_host:
                return None, "invalid_upstream_proxy"
            try:
                sock = socket.create_connection((u_host, u_port), timeout=self.connect_timeout)
                req = (
                    f"CONNECT {host}:{port} HTTP/1.1\r\n"
                    f"Host: {host}:{port}\r\n"
                    f"Proxy-Connection: Keep-Alive\r\n\r\n"
                ).encode("ascii")
                sock.sendall(req)
                buf = b""
                while b"\r\n\r\n" not in buf and len(buf) < 8192:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                first_line = buf.split(b"\r\n", 1)[0].decode("latin1", errors="replace")
                parts = first_line.split()
                if len(parts) < 2 or parts[1] != "200":
                    sock.close()
                    return None, f"upstream_rejected:{first_line[:80]}"
                return sock, "ok"
            except OSError as exc:
                return None, f"upstream_error:{exc}"

        # Direct resolution + anti-SSRF private/loopback/metadata IP block
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            return None, f"dns_error:{exc}"
        if not infos:
            return None, "dns_empty"

        for _fam, _type, _proto, _canon, sockaddr in infos:
            ip_str = sockaddr[0]
            if _is_forbidden_ip(ip_str):
                return None, f"resolved_private_ip:{ip_str}"

        last_err: Exception | None = None
        for fam, stype, proto, _canon, sockaddr in infos:
            s = socket.socket(fam, stype, proto)
            s.settimeout(self.connect_timeout)
            try:
                s.connect(sockaddr)
                return s, "ok"
            except OSError as exc:
                last_err = exc
                s.close()
        return None, f"connect_failed:{last_err}"

    def record(
        self,
        *,
        method: str,
        host: str,
        port: int,
        allowed: bool,
        status: int,
        reason: str,
        bytes_tx: int = 0,
        bytes_rx: int = 0,
    ) -> None:
        if self.audit_log is None:
            return
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "role": self.role,
            "run_id": self.run_id,
            "method": method,
            "host": host,
            "port": port,
            "allowed": allowed,
            "status": status,
            "reason": reason,
            "bytes_tx": bytes_tx,
            "bytes_rx": bytes_rx,
        }
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            with self.audit_log.open("a", encoding="utf-8") as fh:
                fh.write(line)


def _read_http_request(conn: socket.socket) -> tuple[str, str, str, bytes] | None:
    conn.settimeout(15.0)
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            return None
        buf += chunk
        if len(buf) > 65536:
            return None
    header_blob, rest = buf.split(b"\r\n\r\n", 1)
    lines = header_blob.decode("latin1", errors="replace").split("\r\n")
    if not lines:
        return None
    parts = lines[0].split()
    if len(parts) < 2:
        return None
    method = parts[0].upper()
    target = parts[1]
    proto = parts[2] if len(parts) >= 3 else "HTTP/1.1"
    return method, target, proto, rest


def _parse_connect_authority(target: str) -> tuple[str, int] | None:
    if "@" in target or "/" in target:
        return None
    if target.startswith("["):
        # IPv6 literal -> parse so policy explicitly blocks ip_literal_blocked
        end = target.find("]")
        if end < 0:
            return None
        host = target[: end + 1]
        rest = target[end + 1 :]
        if not rest.startswith(":"):
            return None
        try:
            return host, int(rest[1:])
        except ValueError:
            return None
    if ":" not in target:
        return None
    host, port_s = target.rsplit(":", 1)
    try:
        return host, int(port_s)
    except ValueError:
        return None


def _tunnel(client: socket.socket, upstream: socket.socket) -> tuple[int, int]:
    client.setblocking(False)
    upstream.setblocking(False)
    tx = 0
    rx = 0
    sockets = [client, upstream]
    try:
        while True:
            readable, _, errored = select.select(sockets, [], sockets, 60.0)
            if errored or not readable:
                break
            for s in readable:
                try:
                    data = s.recv(32768)
                except OSError:
                    data = b""
                if not data:
                    return tx, rx
                dst = upstream if s is client else client
                view = memoryview(data)
                sent = 0
                while sent < len(data):
                    _, writable, _ = select.select([], [dst], [], 30.0)
                    if not writable:
                        return tx, rx
                    n = dst.send(view[sent:])
                    if n <= 0:
                        return tx, rx
                    sent += n
                if s is client:
                    tx += sent
                else:
                    rx += sent
    except OSError:
        pass
    return tx, rx


def _send_error(conn: socket.socket, status: int, title: str, body: str) -> None:
    payload = body.encode("utf-8")
    resp = (
        f"HTTP/1.1 {status} {title}\r\n"
        f"Content-Type: text/plain; charset=utf-8\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + payload
    try:
        conn.sendall(resp)
    except OSError:
        pass


class _ProxyHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        policy: _ProxyPolicy = self.server.policy  # type: ignore[attr-defined]
        conn: socket.socket = self.request
        try:
            parsed_req = _read_http_request(conn)
        except OSError:
            return
        if parsed_req is None:
            return

        method, target, _proto, _rest = parsed_req
        if method == "CONNECT":
            hp = _parse_connect_authority(target)
            if hp is None:
                policy.record(method=method, host=target, port=0, allowed=False, status=400, reason="bad_connect_target")
                _send_error(conn, 400, "Bad Request", "Malformed CONNECT target\n")
                return
            host, port = hp
            ok, reason = policy.check_target(host, port)
            if not ok:
                policy.record(method=method, host=host, port=port, allowed=False, status=403, reason=reason)
                _send_error(conn, 403, "Forbidden", f"Egress blocked by allowlist: {reason}\n")
                return
            upstream, up_reason = policy.connect_upstream(host, port)
            if upstream is None:
                status = 403 if up_reason.startswith("resolved_private_ip") else 502
                policy.record(method=method, host=host, port=port, allowed=False, status=status, reason=up_reason)
                _send_error(conn, status, "Forbidden" if status == 403 else "Bad Gateway", f"Upstream blocked/failed: {up_reason}\n")
                return
            try:
                conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                tx, rx = _tunnel(conn, upstream)
                policy.record(method=method, host=host, port=port, allowed=True, status=200, reason="ok", bytes_tx=tx, bytes_rx=rx)
            finally:
                try:
                    upstream.close()
                except OSError:
                    pass
            return

        # Non-CONNECT HTTP proxy request (e.g. GET http://example.com/...)
        url = urllib.parse.urlparse(target)
        host = url.hostname or ""
        port = url.port or (443 if url.scheme == "https" else 80)
        ok, reason = policy.check_target(host, port)
        if not ok:
            policy.record(method=method, host=host, port=port, allowed=False, status=403, reason=reason)
            _send_error(conn, 403, "Forbidden", f"Egress blocked by allowlist: {reason}\n")
            return
        # Allowed ports default to 443 only (HTTPS CONNECT); reject plaintext proxy forwarding unless explicitly allowed
        policy.record(method=method, host=host, port=port, allowed=False, status=403, reason="connect_required")
        _send_error(conn, 403, "Forbidden", "Egress blocked: connect_required (only HTTPS CONNECT tunneling is allowed)\n")


class _ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


if hasattr(socketserver, "UnixStreamServer"):
    class _ThreadedUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
else:  # pragma: no cover - Windows fallback
    _ThreadedUnixServer = None  # type: ignore[assignment]


class AllowlistEgressProxy:
    """Managed threaded allowlist proxy supporting TCP or Unix socket binding."""

    def __init__(
        self,
        *,
        allowed_domains: list[str] | tuple[str, ...],
        allowed_ports: list[int] | tuple[int, ...] = (443,),
        audit_log: Path | str | None = None,
        role: str = "gen",
        run_id: str = "",
        listen_host: str = "127.0.0.1",
        listen_port: int = 0,
        unix_socket: Path | str | None = None,
        socket_mode: int = 0o666,
        upstream_proxy: str = "",
    ):
        self.policy = _ProxyPolicy(
            allowed_domains=allowed_domains,
            allowed_ports=allowed_ports,
            audit_log=audit_log,
            role=role,
            run_id=run_id,
            upstream_proxy=upstream_proxy,
        )
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.unix_socket = Path(unix_socket) if unix_socket else None
        self.socket_mode = socket_mode
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self.bind_port: int = 0

    @property
    def proxy_url(self) -> str:
        if self.unix_socket is not None:
            return "http://127.0.0.1:3128"
        return f"http://{self.listen_host}:{self.bind_port}"

    def start(self) -> "AllowlistEgressProxy":
        if self.unix_socket is not None:
            if _ThreadedUnixServer is None:
                raise RuntimeError("UnixStreamServer unavailable on this OS")
            self.unix_socket.parent.mkdir(parents=True, exist_ok=True)
            if self.unix_socket.exists():
                self.unix_socket.unlink()
            self._server = _ThreadedUnixServer(str(self.unix_socket), _ProxyHandler)
            os.chmod(self.unix_socket, self.socket_mode)
        else:
            self._server = _ThreadedTCPServer((self.listen_host, self.listen_port), _ProxyHandler)
            self.bind_port = int(self._server.server_address[1])
        self._server.policy = self.policy
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            finally:
                self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self.unix_socket is not None and self.unix_socket.exists():
            try:
                self.unix_socket.unlink()
            except OSError:
                pass

    def __enter__(self) -> "AllowlistEgressProxy":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FunCAD dual-sandbox allowlist egress proxy")
    parser.add_argument("--unix-socket", type=Path, default=None)
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=0)
    parser.add_argument("--allowed-domains", required=True, help="Comma-separated domain allowlist")
    parser.add_argument("--allowed-ports", default="443", help="Comma-separated port allowlist")
    parser.add_argument("--audit-log", type=Path, default=None)
    parser.add_argument("--role", default="gen")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--upstream-proxy", default="")
    args = parser.parse_args(argv)

    domains = [d.strip() for d in args.allowed_domains.split(",") if d.strip()]
    ports = [int(p.strip()) for p in args.allowed_ports.split(",") if p.strip()]

    proxy = AllowlistEgressProxy(
        allowed_domains=domains,
        allowed_ports=ports,
        audit_log=args.audit_log,
        role=args.role,
        run_id=args.run_id,
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        unix_socket=args.unix_socket,
        upstream_proxy=args.upstream_proxy,
    )
    proxy.start()
    print(
        json.dumps(
            {
                "ready": True,
                "unix_socket": str(args.unix_socket) if args.unix_socket else None,
                "host": args.listen_host if not args.unix_socket else None,
                "port": proxy.bind_port if not args.unix_socket else None,
            }
        ),
        flush=True,
    )
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        proxy.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
