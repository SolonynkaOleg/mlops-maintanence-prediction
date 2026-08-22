from pathlib import Path


def test_haproxy_routes_only_ready_api_replicas() -> None:
    root = Path(__file__).resolve().parents[2]
    config = (root / "deploy/haproxy.cfg").read_text(encoding="utf-8")
    compose = (root / "compose.yaml").read_text(encoding="utf-8")

    assert "option httpchk GET /health/ready" in config
    assert "http-check expect status 200" in config
    assert "server-template api" in config
    api_section = compose.split("  api:", maxsplit=1)[1].split(
        "  load-balancer:", maxsplit=1
    )[0]
    assert "container_name:" not in api_section
    assert "ports:" not in api_section
    assert '"8000:8080"' in compose
