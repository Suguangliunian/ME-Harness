"""Zero-dependency Linux privilege-drop, rlimit, and in-netns proxy forwarder (jail.py).

Designed to run inside a bubblewrap (`bwrap --unshare-net --unshare-pid ...`)
isolated namespace on Linux hosts without Docker (e.g. Pro6000 Gen worker):
  1. Brings up loopback interface (`lo`) in the isolated network namespace
     (via pure-Python SIOCSIFFLAGS ioctl; no external routes exist).
  2. Drops supplementary groups, transitions to non-root uid:gid (clearing all
     Linux capabilities: CapEff = 0), and enforces PR_SET_NO_NEW_PRIVS = 1.
  3. Applies RLIMIT_AS, RLIMIT_FSIZE, and RLIMIT_NPROC resource limits.
  4. When --net proxy --egress-sock /run/egress.sock is set, launches a local
     127.0.0.1:<port> -> /run/egress.sock TCP-to-Unix-socket bridge inside the
     isolated netns (running strictly as the unprivileged uid with NoNewPrivs=1),
     spawns the target command, forwards exit code, and cleans up on exit.
  5. When --net none is set, execs the target command directly with zero network.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import os
import resource
import select
import signal
import socket
import struct
import subprocess
import sys
import threading

PR_SET_NO_NEW_PRIVS = 38
SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 0x1
IFF_RUNNING = 0x40


def _bring_up_loopback() -> None:
    """Bring up 'lo' inside the isolated network namespace using SIOCSIFFLAGS."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        ifreq = struct.pack("16sH14s", b"lo", 0, b"")
        res = fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifreq)
        flags = struct.unpack("16sH14s", res)[1]
        flags |= IFF_UP | IFF_RUNNING
        ifreq_up = struct.pack("16sH14s", b"lo", flags, b"")
        fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, ifreq_up)
    except OSError:
        # Best-effort if unprivileged userns already brought lo up
        pass
    finally:
        sock.close()


def _drop_privileges(uid: int, gid: int) -> None:
    if os.geteuid() == 0:
        os.setgroups([])
        os.setresgid(gid, gid, gid)
        os.setresuid(uid, uid, uid)
    # Enforce PR_SET_NO_NEW_PRIVS = 1 unconditionally
    libc = ctypes.CDLL(None, use_errno=True)
    ret = libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    if ret != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")


def _apply_rlimits(as_gib: int, fsize_gib: int, nproc: int) -> None:
    def _set_safe(res_id: int, limit_val: int) -> None:
        if limit_val <= 0:
            return
        try:
            _soft, hard = resource.getrlimit(res_id)
            target = limit_val
            if hard != resource.RLIM_INFINITY and target > hard:
                target = hard
            resource.setrlimit(res_id, (target, target))
        except (OSError, ValueError):
            pass

    if as_gib > 0:
        _set_safe(resource.RLIMIT_AS, int(as_gib) * 1024 * 1024 * 1024)
    if fsize_gib > 0:
        _set_safe(resource.RLIMIT_FSIZE, int(fsize_gib) * 1024 * 1024 * 1024)
    if nproc > 0 and hasattr(resource, "RLIMIT_NPROC"):
        _set_safe(resource.RLIMIT_NPROC, int(nproc))


def _relay_pair(a: socket.socket, b: socket.socket) -> None:
    a.setblocking(False)
    b.setblocking(False)
    try:
        while True:
            r, _, e = select.select([a, b], [], [a, b], 60.0)
            if e or not r:
                break
            for s in r:
                try:
                    data = s.recv(32768)
                except OSError:
                    data = b""
                if not data:
                    return
                dst = b if s is a else a
                view = memoryview(data)
                sent = 0
                while sent < len(data):
                    _, w, _ = select.select([], [dst], [], 30.0)
                    if not w:
                        return
                    n = dst.send(view[sent:])
                    if n <= 0:
                        return
                    sent += n
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.close()
            except OSError:
                pass


class _LoopbackToUnixBridge:
    def __init__(self, listen_port: int, unix_sock_path: str):
        self.listen_port = listen_port
        self.unix_sock_path = unix_sock_path
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", listen_port))
        self._srv.listen(64)
        self._srv.settimeout(0.5)
        self.actual_port = int(self._srv.getsockname()[1])
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _handle(self, client: socket.socket) -> None:
        try:
            up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            up.settimeout(15.0)
            up.connect(self.unix_sock_path)
        except OSError:
            try:
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            client.close()
            return
        _relay_pair(client, up)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                client, _addr = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle, args=(client,), daemon=True)
            t.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drop privileges, isolate network, and exec sandbox payload")
    parser.add_argument("--uid", type=int, required=True)
    parser.add_argument("--gid", type=int, required=True)
    parser.add_argument("--net", choices=("none", "proxy"), default="none")
    parser.add_argument("--egress-sock", default="/run/egress.sock")
    parser.add_argument("--proxy-port", type=int, default=3128)
    parser.add_argument("--as-gib", type=int, default=64)
    parser.add_argument("--fsize-gib", type=int, default=8)
    parser.add_argument("--nproc", type=int, default=4096)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Missing command after --")

    if args.net == "proxy":
        _bring_up_loopback()

    _drop_privileges(args.uid, args.gid)
    _apply_rlimits(args.as_gib, args.fsize_gib, args.nproc)

    if args.net == "none":
        os.execvpe(cmd[0], cmd, os.environ)
        return 127

    bridge = _LoopbackToUnixBridge(args.proxy_port, args.egress_sock)
    bridge.start()
    env = dict(os.environ)
    proxy_url = f"http://127.0.0.1:{bridge.actual_port}"
    env["HTTP_PROXY"] = proxy_url
    env["HTTPS_PROXY"] = proxy_url
    env["http_proxy"] = proxy_url
    env["https_proxy"] = proxy_url
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    child: subprocess.Popen[bytes] | None = None

    def _forward_sig(signum: int, _frame: object) -> None:
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except OSError:
                pass

    signal.signal(signal.SIGTERM, _forward_sig)
    signal.signal(signal.SIGINT, _forward_sig)

    try:
        child = subprocess.Popen(cmd, env=env)
        return int(child.wait())
    finally:
        bridge.stop()


if __name__ == "__main__":
    raise SystemExit(main())
