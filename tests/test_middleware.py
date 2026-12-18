"""Tests for HTTP logging middleware hardening (1.0.0 plan, Task 5).

The middleware must never fail a request because of its own logging concerns:
unparseable bodies are recorded as None (the MCP stack parses bodies itself),
HTTP exceptions keep their real status codes, and only genuinely unexpected
errors become 500 ERR_UNEXPECTED.
"""

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.main import app, log_middleware

tclient = TestClient(app)


def _minimal_app_with_middleware() -> FastAPI:
    """A tiny app carrying the production log middleware, so middleware
    behavior can be tested without the MCP stack's lifespan requirements."""
    test_app = FastAPI()
    test_app.middleware("http")(log_middleware)

    @test_app.post("/echo")
    async def echo(request: Request) -> dict:
        return {"body": request.state.body, "req_id": request.state.req_id}

    return test_app


class TestLogMiddleware:
    def test_unknown_path_returns_404(self):
        # Routing 404s must not be masked as 500 ERR_UNEXPECTED.
        response = tclient.get("/definitely-not-a-route")
        assert response.status_code == 404

    def test_malformed_json_body_is_not_a_middleware_500(self):
        # Before Task 5 the middleware's json.loads turned any unparseable
        # body into a 500; now the MCP stack decides (JSON-RPC parse error).
        with TestClient(app) as client:
            response = client.post(
                "/mcp-server/",
                content=b"{not-json",
                headers={
                    "content-type": "application/json",
                    "accept": "application/json, text/event-stream",
                },
            )
        assert response.status_code != 500
        assert "ERR_UNEXPECTED" not in response.text

    def test_valid_json_body_is_recorded(self):
        client = TestClient(_minimal_app_with_middleware())
        response = client.post("/echo", json={"hello": "world"})
        assert response.status_code == 200
        data = response.json()
        assert data["body"] == {"hello": "world"}
        assert data["req_id"]  # middleware assigned a request id

    def test_unparseable_body_is_recorded_as_none(self):
        client = TestClient(_minimal_app_with_middleware())
        response = client.post("/echo", content=b"{not-json")
        assert response.status_code == 200
        assert response.json()["body"] is None
