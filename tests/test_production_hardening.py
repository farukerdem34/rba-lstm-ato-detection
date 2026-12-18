"""P0.5: Production hardening tests (private IP, dedup, out-of-order, store-backed feedback, 1K users)."""

from __future__ import annotations

import pytest

from core.features.parsing import is_private_ip_value


@pytest.mark.parametrize(
    ("ip", "expected"),
    [
        ("10.0.0.1", 1.0),
        ("172.16.0.1", 1.0),
        ("172.31.255.254", 1.0),
        ("192.168.1.100", 1.0),
        ("127.0.0.1", 1.0),
        ("100.64.0.1", 1.0),  # CGNAT
        ("169.254.1.1", 1.0),  # link-local
        ("::1", 1.0),
        ("fc00::1", 1.0),
        ("fd12:3456::1", 1.0),
        ("fe80::1", 1.0),
        ("::ffff:10.0.0.1", 1.0),
        ("  10.1.2.3  ", 1.0),
        ("8.8.8.8", 0.0),
        ("172.15.255.255", 0.0),
        ("172.32.0.1", 0.0),
        ("::ffff:8.8.8.8", 0.0),
        ("2001:4860:4860::8888", 0.0),
        ("", 0.0),
        ("not-an-ip", 0.0),
    ],
)
def test_is_private_ip_value(ip: str, expected: float) -> None:
    assert is_private_ip_value(ip) == expected
