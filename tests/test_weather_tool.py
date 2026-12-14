"""Unit tests for Module 3: Weather Forecast Tool (Open-Meteo)."""

from __future__ import annotations

from datetime import date

import httpx

from tripmate.tools.weather import WeatherTool


def _make_mock_weather_tool(handler) -> WeatherTool:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return WeatherTool(
        timeout_sec=5.0,
        http_client=client,
        today_fn=lambda: date(2026, 12, 14),
    )


def test_weather_short_range_forecast_returns_consistent_schema() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"name": "Paris", "country": "France", "latitude": 48.85, "longitude": 2.35}
                    ]
                },
            )
        if "api.open-meteo.com/v1/forecast" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "daily": {
                        "temperature_2m_min": [3.2],
                        "temperature_2m_max": [8.7],
                        "precipitation_sum": [2.4],
                        "weather_code": [61],
                    }
                },
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    tool = _make_mock_weather_tool(handler)
    result = tool.get_weather_forecast("Paris", "2026-12-18")

    assert result["status"] == "ok"
    assert result["data_type"] == "forecast"
    assert result["city"] == "Paris, France"
    assert result["source"] == "open-meteo-forecast"
    assert result["temp_range_c"] == [3.2, 8.7]
    assert result["precipitation_mm"] == 2.4
    assert "light rain" in result["conditions"]


def test_weather_monthly_climatology_uses_archive_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"name": "Tokyo", "country": "Japan", "latitude": 35.69, "longitude": 139.69}
                    ]
                },
            )
        if "archive-api.open-meteo.com/v1/archive" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "daily": {
                        "temperature_2m_min": [8.0, 9.0, 10.0],
                        "temperature_2m_max": [16.0, 17.0, 18.0],
                        "precipitation_sum": [0.0, 5.5, 1.5],
                        "weather_code": [1, 1, 3],
                    }
                },
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    tool = _make_mock_weather_tool(handler)
    result = tool.get_weather_forecast("Tokyo", "November")

    assert result["status"] == "ok"
    assert result["data_type"] == "historical_climatology"
    assert result["city"] == "Tokyo, Japan"
    assert result["source"] == "open-meteo-archive"
    assert result["temp_range_c"] == [9.0, 17.0]
    assert result["precipitation_mm"] == 7.0
    assert "mainly clear" in result["conditions"]


def test_weather_unknown_city_returns_structured_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    tool = _make_mock_weather_tool(handler)
    result = tool.get_weather_forecast("Atlantis", "June")

    assert result["status"] == "error"
    assert result["temp_range_c"] is None
    assert "could not be found" in result["error"]


def test_weather_incomplete_data_returns_structured_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={"results": [{"name": "Cairo", "country": "Egypt", "latitude": 30.0, "longitude": 31.2}]},
            )
        return httpx.Response(200, json={"daily": {"temperature_2m_min": [], "temperature_2m_max": []}})

    tool = _make_mock_weather_tool(handler)
    result = tool.get_weather_forecast("Cairo", "March")

    assert result["status"] == "error"
    assert "Incomplete" in result["error"]


def test_weather_timeout_returns_structured_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    tool = _make_mock_weather_tool(handler)
    result = tool.get_weather_forecast("Reykjavik", "January")

    assert result["status"] == "error"
    assert "timed out" in result["error"].lower()


def test_weather_http_failure_returns_structured_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"reason": "Service unavailable"})

    tool = _make_mock_weather_tool(handler)
    result = tool.get_weather_forecast("Paris", "May")

    assert result["status"] == "error"
    assert "failed" in result["error"].lower()


def test_weather_input_validation_errors() -> None:
    tool = _make_mock_weather_tool(lambda req: httpx.Response(200, json={}))

    empty_city = tool.get_weather_forecast("", "November")
    assert empty_city["status"] == "error"
    assert "City" in empty_city["error"]

    empty_date = tool.get_weather_forecast("Tokyo", "  ")
    assert empty_date["status"] == "error"
    assert "date_or_month" in empty_date["error"]

    bad_date = tool.get_weather_forecast("Tokyo", "not-a-date")
    assert bad_date["status"] == "error"
    assert bad_date["data_type"] == "error"
    assert "Unrecognized" in bad_date["error"]

    numeric_city = tool.get_weather_forecast("12345", "April")
    assert numeric_city["status"] == "error"
    assert numeric_city["data_type"] == "error"
    assert "valid city name" in numeric_city["error"]


def test_weather_ttl_cache_and_geocoding_reuse() -> None:
    http_calls = {"geo": 0, "archive": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "geocoding-api.open-meteo.com" in url:
            http_calls["geo"] += 1
            return httpx.Response(
                200,
                json={"results": [{"name": "Tokyo", "country": "Japan", "latitude": 35.69, "longitude": 139.69}]},
            )
        http_calls["archive"] += 1
        return httpx.Response(
            200,
            json={
                "daily": {
                    "temperature_2m_min": [8.0],
                    "temperature_2m_max": [16.0],
                    "precipitation_sum": [2.0],
                    "weather_code": [1],
                }
            },
        )

    tool = _make_mock_weather_tool(handler)
    first = tool.get_weather_forecast("Tokyo", "November")
    second = tool.get_weather_forecast("tokyo", "nov")
    third = tool.get_weather_forecast("Tokyo", "December")

    assert first["cached"] is False
    assert second["cached"] is True
    assert third["cached"] is False
    # Geocoding happened only once; archive ran twice (Nov + Dec)
    assert http_calls["geo"] == 1
    assert http_calls["archive"] == 2
