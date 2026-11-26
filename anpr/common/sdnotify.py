"""Minimal systemd notify protocol (READY, WATCHDOG, STATUS) without extra dependencies.

Does nothing when not started by systemd (NOTIFY_SOCKET unset), so the same code runs
from a terminal and in tests.
"""
import os
import socket
import time


class Notifier(object):
    def __init__(self):
        addr = os.environ.get("NOTIFY_SOCKET")
        if addr and addr.startswith("@"):
            addr = "\0" + addr[1:]  # abstract namespace
        self.addr = addr
        self.sock = None
        if addr:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        usec = os.environ.get("WATCHDOG_USEC")
        # Ping at half the watchdog interval; default 5 s when not configured.
        self.watchdog_interval = (int(usec) / 1e6 / 2.0) if usec and usec.isdigit() else 5.0
        self._last_ping = 0.0

    @property
    def enabled(self):
        return self.sock is not None

    def send(self, msg):
        if not self.sock:
            return False
        try:
            self.sock.sendto(msg.encode("utf-8"), self.addr)
            return True
        except (OSError, IOError):
            return False

    def ready(self, status=None):
        self.send("READY=1" + ("\nSTATUS=%s" % status if status else ""))

    def status(self, text):
        self.send("STATUS=%s" % text)

    def watchdog(self, force=False):
        """Ping the watchdog, rate-limited; call it from the main loop."""
        now = time.monotonic()
        if force or now - self._last_ping >= self.watchdog_interval:
            self._last_ping = now
            self.send("WATCHDOG=1")

    def stopping(self):
        self.send("STOPPING=1")
