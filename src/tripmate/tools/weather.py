"""Module 3: Weather Forecast Tool powered by keyless Open-Meteo APIs."""

from __future__ import annotations

import calendar
import re
import threading
import time
from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any

import httpx

from tripmate.models import WeatherForecast

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# WMO Weather interpretation codes (WW) mapped to concise human-readable summaries.
WMO_CODE_DESCRIPTIONS: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "severe thunderstorms with hail",
}

MONTH_LOOKUP: dict[str, int] = {}
for _m in range(1, 13):
    MONTH_LOOKUP[calendar.month_name[_m].lower()] = _m
    MONTH_LOOKUP[calendar.month_abbr[_m].lower()] = _m

_SEASON_MID_MONTHS: dict[str, int] = {
    "spring": 4,
    "summer": 7,
    "autumn": 10,
    "fall": 10,
    "winter": 1,
}


def _describe_temperature(avg_temp_c: float) -> str:
    if avg_temp_c <= 2:
        return "cold"
    if avg_temp_c <= 12:
        return "chilly"
    if avg_temp_c <= 20:
        return "mild"
    if avg_temp_c <= 28:
        return "warm"
    return "hot"


def _parse_date_or_month(
    raw: str,
    today: date | None = None,
) -> tuple[str, date | int]:
    """Parse date_or_month into either ('date', date) or ('month', month_int)."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("date_or_month must not be empty.")

    ref_today = today or date.today()
    lowered = cleaned.lower()

    if lowered in ("today", "now"):
        return ("date", ref_today)
    if lowered == "tomorrow":
        return ("date", ref_today + timedelta(days=1))

    if lowered in MONTH_LOOKUP:
        return ("month", MONTH_LOOKUP[lowered])

    # Handle formats like "November 2026" or "Nov 2026"
    month_year_match = re.fullmatch(r"([a-zA-Z]+)\s+\d{4}", lowered)
    if month_year_match and month_year_match.group(1) in MONTH_LOOKUP:
        return ("month", MONTH_LOOKUP[month_year_match.group(1)])

    if lowered in _SEASON_MID_MONTHS:
        return ("month", _SEASON_MID_MONTHS[lowered])

    # Try ISO date YYYY-MM-DD and common month-day formats.
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%B %d, %Y", "%b %d, %Y"):
        try:
            parsed = datetime.strptime(cleaned, fmt).date()
            return ("date", parsed)
        except ValueError:
            continue

    for fmt in ("%B %d", "%b %d", "%d %B", "%d %b"):
        try:
            parsed = datetime.strptime(cleaned, fmt).date().replace(year=ref_today.year)
            if parsed < ref_today - timedelta(days=30):
                parsed = parsed.replace(year=ref_today.year + 1)
            return ("date", parsed)
        except ValueError:
            continue

    raise ValueError(
        f"Unrecognized date_or_month '{raw}'. Provide a month name (e.g. 'November') "
        "or an ISO date (YYYY-MM-DD)."
    )


def _archive_window_for_month(month: int, today: date) -> tuple[date, date]:
    """Return a completed historical calendar month window for seasonal climatology."""
    year = today.year if month < today.month else today.year - 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


class WeatherTool:
    """Weather forecast and seasonal climate lookup backed by Open-Meteo with TTL caching."""

    def __init__(
        self,
        timeout_sec: float = 8.0,
        http_client: httpx.Client | None = None,
        today_fn: Any = None,
        forecast_cache_ttl_sec: float = 1800.0,
        climate_cache_ttl_sec: float = 86400.0,
    ) -> None:
        self._timeout_sec = timeout_sec
        self._external_client = http_client
        self._shared_client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self._today_fn = today_fn or date.today
        self._forecast_cache_ttl = forecast_cache_ttl_sec
        self._climate_cache_ttl = climate_cache_ttl_sec
        self._geocode_cache: dict[str, tuple[str, float, float]] = {}
        self._weather_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self._cache_lock = threading.Lock()

    def _get_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        with self._client_lock:
            if self._shared_client is None:
                self._shared_client = httpx.Client(timeout=self._timeout_sec)
            return self._shared_client

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        client = self._get_client()
        response = client.get(url, params=params, timeout=self._timeout_sec)
        response.raise_for_status()
        return response.json()

    def _geocode_city(self, city: str) -> tuple[str, float, float]:
        cache_key = city.strip().lower()
        with self._cache_lock:
            cached_geo = self._geocode_cache.get(cache_key)
        if cached_geo is not None:
            return cached_geo

        data = self._get_json(
            GEOCODING_URL,
            {"name": city, "count": 1, "language": "en", "format": "json"},
        )
        results = data.get("results") or []
        if not results:
            raise LookupError(f"City '{city}' could not be found in Open-Meteo geocoding.")
        top = results[0]
        resolved_name = top.get("name", city)
        country = top.get("country", "")
        display = f"{resolved_name}, {country}" if country else resolved_name
        coords = (display, float(top["latitude"]), float(top["longitude"]))
        with self._cache_lock:
            self._geocode_cache[cache_key] = coords
        return coords

    def _fetch_forecast_day(
        self,
        lat: float,
        lon: float,
        target_date: date,
    ) -> tuple[list[float], float, str, str]:
        date_str = target_date.isoformat()
        data = self._get_json(
            FORECAST_URL,
            {
                "latitude": lat,
                "longitude": lon,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
                "start_date": date_str,
                "end_date": date_str,
            },
        )
        daily = data.get("daily") or {}
        mins = daily.get("temperature_2m_min") or []
        maxs = daily.get("temperature_2m_max") or []
        precs = daily.get("precipitation_sum") or []
        codes = daily.get("weather_code") or []

        if not mins or not maxs or mins[0] is None or maxs[0] is None:
            raise ValueError(f"Incomplete forecast data returned for {date_str}.")

        t_min = round(float(mins[0]), 1)
        t_max = round(float(maxs[0]), 1)
        precip = round(float(precs[0]), 1) if precs and precs[0] is not None else 0.0
        code = int(codes[0]) if codes and codes[0] is not None else 0
        wmo_desc = WMO_CODE_DESCRIPTIONS.get(code, "variable conditions")
        temp_desc = _describe_temperature((t_min + t_max) / 2.0)
        conditions = f"{temp_desc}, {wmo_desc}"
        return (
            [t_min, t_max],
            precip,
            conditions,
            f"Short-range daily forecast from Open-Meteo for {date_str}.",
        )

    def _fetch_monthly_normal(
        self,
        lat: float,
        lon: float,
        month: int,
        today: date,
    ) -> tuple[list[float], float, str, str]:
        start_d, end_d = _archive_window_for_month(month, today)
        data = self._get_json(
            ARCHIVE_URL,
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start_d.isoformat(),
                "end_date": end_d.isoformat(),
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
            },
        )
        daily = data.get("daily") or {}
        mins = [float(x) for x in (daily.get("temperature_2m_min") or []) if x is not None]
        maxs = [float(x) for x in (daily.get("temperature_2m_max") or []) if x is not None]
        precs = [float(x) for x in (daily.get("precipitation_sum") or []) if x is not None]
        codes = [int(x) for x in (daily.get("weather_code") or []) if x is not None]

        if not mins or not maxs:
            month_name = calendar.month_name[month]
            raise ValueError(f"Incomplete historical weather data returned for {month_name}.")

        avg_min = round(sum(mins) / len(mins), 1)
        avg_max = round(sum(maxs) / len(maxs), 1)
        total_precip = round(sum(precs), 1) if precs else 0.0

        dominant_code = Counter(codes).most_common(1)[0][0] if codes else 2
        wmo_desc = WMO_CODE_DESCRIPTIONS.get(dominant_code, "variable conditions")
        temp_desc = _describe_temperature((avg_min + avg_max) / 2.0)
        conditions = f"{temp_desc}, typically {wmo_desc}"
        month_name = calendar.month_name[month]
        notes = (
            f"Seasonal baseline computed from Open-Meteo historical daily data "
            f"for {month_name} ({start_d.year})."
        )
        return [avg_min, avg_max], total_precip, conditions, notes

    def get_weather_forecast(self, city: str, date_or_month: str) -> dict[str, Any]:
        """Get expected weather conditions and temperature range for a city and date/month.

        Args:
            city: Destination city name (e.g., "Tokyo", "Paris").
            date_or_month: A month name (e.g., "November") or date (e.g., "2026-12-20").

        Returns:
            Consistent dictionary matching the WeatherForecast schema.
        """
        city_clean = city.strip() if isinstance(city, str) else ""
        date_clean = date_or_month.strip() if isinstance(date_or_month, str) else ""

        if not city_clean or not any(ch.isalpha() for ch in city_clean):
            return WeatherForecast(
                city=city_clean,
                date_or_month=date_clean,
                status="error",
                data_type="error",
                source="validation",
                error="City name must be a non-empty valid city name (e.g. 'Tokyo', 'Paris').",
            ).model_dump()

        if not date_clean:
            return WeatherForecast(
                city=city_clean,
                date_or_month="",
                status="error",
                data_type="error",
                source="validation",
                error="date_or_month must not be empty. Provide a month name or ISO date.",
            ).model_dump()

        try:
            today: date = self._today_fn()
            kind, parsed_value = _parse_date_or_month(date_clean, today=today)
            norm_period = (
                parsed_value.isoformat()
                if isinstance(parsed_value, date)
                else f"month:{parsed_value}"
            )
            cache_key = (city_clean.lower(), norm_period)
            now_mono = time.monotonic()
            with self._cache_lock:
                cached_entry = self._weather_cache.get(cache_key)
                if cached_entry is not None:
                    expires_at, cached_payload = cached_entry
                    if now_mono < expires_at:
                        return {**cached_payload, "cached": True}
                    del self._weather_cache[cache_key]

            resolved_city, lat, lon = self._geocode_city(city_clean)

            if kind == "date" and isinstance(parsed_value, date):
                days_ahead = (parsed_value - today).days
                if 0 <= days_ahead <= 15:
                    temp_range, precip, conditions, notes = self._fetch_forecast_day(
                        lat, lon, parsed_value
                    )
                    source = "open-meteo-forecast"
                    data_type = "forecast"
                    ttl = self._forecast_cache_ttl
                else:
                    temp_range, precip, conditions, notes = self._fetch_monthly_normal(
                        lat, lon, parsed_value.month, today
                    )
                    source = "open-meteo-archive"
                    data_type = "historical_climatology"
                    ttl = self._climate_cache_ttl
            else:
                assert isinstance(parsed_value, int)
                temp_range, precip, conditions, notes = self._fetch_monthly_normal(
                    lat, lon, parsed_value, today
                )
                source = "open-meteo-archive"
                data_type = "historical_climatology"
                ttl = self._climate_cache_ttl

            payload = WeatherForecast(
                city=resolved_city,
                date_or_month=date_clean,
                status="ok",
                data_type=data_type,
                source=source,
                cached=False,
                conditions=conditions,
                temp_range_c=temp_range,
                precipitation_mm=precip,
                notes=notes,
            ).model_dump()
            if ttl > 0:
                with self._cache_lock:
                    self._weather_cache[cache_key] = (time.monotonic() + ttl, dict(payload))
            return payload

        except ValueError as exc:
            return WeatherForecast(
                city=city_clean,
                date_or_month=date_clean,
                status="error",
                data_type="error",
                source="open-meteo",
                error=str(exc),
            ).model_dump()
        except LookupError as exc:
            return WeatherForecast(
                city=city_clean,
                date_or_month=date_clean,
                status="error",
                data_type="error",
                source="open-meteo-geocoding",
                error=str(exc),
            ).model_dump()
        except httpx.TimeoutException:
            return WeatherForecast(
                city=city_clean,
                date_or_month=date_clean,
                status="error",
                data_type="error",
                source="open-meteo",
                error=(
                    f"Weather API timed out after {self._timeout_sec}s while looking up "
                    f"'{city_clean}'."
                ),
            ).model_dump()
        except (httpx.HTTPStatusError, httpx.RequestError) as exc:
            return WeatherForecast(
                city=city_clean,
                date_or_month=date_clean,
                status="error",
                data_type="error",
                source="open-meteo",
                error=f"Weather API request failed: {exc}",
            ).model_dump()
