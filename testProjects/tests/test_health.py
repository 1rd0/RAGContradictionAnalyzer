from app.main import health


def test_health() -> None:
    resp = health()
    assert resp["status"] in {"ok", "degraded"}
    assert "vector_backend" in resp
    assert "vector_ok" in resp
    assert "vector_last_error" in resp
    assert "degradations" in resp
    assert isinstance(resp["degradations"], list)
    assert "llm" in resp
