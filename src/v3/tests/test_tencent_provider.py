"""Offline tests for the tencent provider host switch, fallback and rate limits.

No network: every provider call is monkeypatched to a local stub.
"""
import types

import pytest

from src.v3.providers import Bucket, CircuitError, Empty, Job, Tencent, WafBlocked

J = Job("600519.SH", "2024-01-01", "2024-12-31")


def raw_day(tx="sh600519"):
    return {"data": {tx: {"day": [["2024-01-02", "10", "11", "12", "9", "20"]]}}}


def qfq_day(tx="sh600519"):
    return {"data": {tx: {"qfqday": [["2024-01-02", "10", "10.5", "12", "9", "20"]]}}}


def test_primary_host_is_bare_ifzq_and_web_is_fallback():
    assert Tencent.hosts[0] == "https://ifzq.gtimg.cn"
    assert Tencent.hosts[1] == "https://web.ifzq.gtimg.cn"


def test_tencent_rate_and_jitter_and_headers():
    assert 0.5 <= Tencent.rate <= 1.2
    assert isinstance(Tencent.jitter, tuple) and Tencent.jitter == (0.05, 0.2)
    assert "User-Agent" in Tencent.headers and "Chrome" in Tencent.headers["User-Agent"]
    assert Tencent.headers["Referer"].startswith("https://gu.qq.com")


def test_fetch_uses_primary_host_and_sends_browser_headers(monkeypatch):
    calls = []

    def fake_get(self, url, **kwargs):
        calls.append((url, kwargs.get("headers")))
        if url.endswith("qfq"):
            return qfq_day()
        return raw_day()

    monkeypatch.setattr(Tencent, "get", fake_get)
    rows = Tencent().fetch(J)
    assert rows and rows[0]["qfq_close"] == 10.5
    hosts = [u.split("/appstock")[0] for u, _ in calls]
    assert hosts == ["https://ifzq.gtimg.cn", "https://ifzq.gtimg.cn"]
    for _, headers in calls:
        assert headers["User-Agent"] == Tencent.headers["User-Agent"]
        assert headers["Referer"] == "https://gu.qq.com/"


def test_primary_waf_falls_back_to_web_host(monkeypatch):
    calls = []

    def fake_get(self, url, **kwargs):
        calls.append(url)
        if url.startswith("https://ifzq.gtimg.cn"):
            raise WafBlocked("tencent WAF HTTP 501")
        if url.endswith("qfq"):
            return qfq_day()
        return raw_day()

    monkeypatch.setattr(Tencent, "get", fake_get)
    rows = Tencent().fetch(J)
    assert rows and rows[0]["close"] == 11.0
    assert calls[0].startswith("https://ifzq.gtimg.cn")

    # Both hosts blocked -> the last WAF error surfaces, no silent empty result.
    monkeypatch.setattr(Tencent, "get", lambda self, url, **kw: (_ for _ in ()).throw(
        WafBlocked("tencent WAF HTTP 501")))
    with pytest.raises(WafBlocked):
        Tencent().fetch(J)


def test_generic_circuit_error_is_not_swallowed_by_host_fallback(monkeypatch):
    def fake_get(self, url, **kwargs):
        raise CircuitError("blocked HTTP 429")

    monkeypatch.setattr(Tencent, "get", fake_get)
    with pytest.raises(CircuitError):
        Tencent().fetch(J)


def test_bucket_jitter_bounds(monkeypatch):
    slept = []
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    b = Bucket(1.1, (0.05, 0.2))
    b.take()
    assert slept and 0.05 <= slept[0] <= 0.2
    assert b.rate == 1.1
    assert Tencent.rate == 1.1 and Tencent.jitter == (0.05, 0.2)


def test_bucket_without_jitter_keeps_original_behaviour(monkeypatch):
    slept = []
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    b = Bucket(2)
    b.take()
    assert slept == [0]
