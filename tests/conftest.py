"""Rules for all tests: no internet, so no test can cost money or need a real key."""

import socket

import pytest

LOCAL = ("127.0.0.1", "::1", "localhost")


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    """A test that forgets its fake fails here instead of calling a real, paid service."""
    connect = socket.socket.connect

    def guarded(self, address):
        if isinstance(address, tuple) and address[0] not in LOCAL:
            pytest.fail(f"test tried to reach the internet: {address[0]}")
        return connect(self, address)  # Windows and asyncio use local sockets inside

    def no_lookup(host, *args, **kwargs):
        if host not in (*LOCAL, None):
            pytest.fail(f"test tried to reach the internet: {host}")
        return lookup(host, *args, **kwargs)

    lookup = socket.getaddrinfo
    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "getaddrinfo", no_lookup)
