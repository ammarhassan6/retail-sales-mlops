"""WEB PAGE TESTS: the browser page at "/" is served with its CSS/JS and safe headers,
and adding it did not change the JSON API."""

from tests.test_api import artifacts, client  # noqa: F401  (re-use the API test fixtures)


def test_page_is_served(client):  # noqa: F811
    response = client.get("/")
    assert response.status_code == 200
    assert response.mimetype == "text/html"
    page = response.get_data(as_text=True)
    assert "Store replenishment" in page
    assert "/static/app.js" in page and "/static/app.css" in page


def test_static_files_are_served(client):  # noqa: F811
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200


def test_security_headers_on_page_and_api(client):  # noqa: F811
    for path in ["/", "/health"]:
        headers = client.get(path).headers
        policy = headers["Content-Security-Policy"]
        assert "script-src 'self'" in policy            # no inline or foreign scripts
        assert "frame-ancestors 'none'" in policy        # can't be framed (clickjacking)
        assert headers["X-Content-Type-Options"] == "nosniff"


def test_api_still_returns_json(client):  # noqa: F811
    assert client.get("/health").get_json()["status"] == "ok"
    assert client.get("/unknown-page").get_json() == {"error": "Not Found"}
