"""GPS coordinate validation and geodesic distance helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

EARTH_RADIUS_METERS = 6_371_000.0


def parse_float(value: Any, field_name: str) -> float:
    """Parse a finite float value, rejecting booleans, None, and NaN/Inf."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"'{field_name}' is required and must be a valid number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{field_name}' must be a finite number.")
    return num


def validate_gps_coordinates(
    latitude: Any,
    longitude: Any,
) -> Tuple[float, float]:
    """Validate latitude [-90, 90] and longitude [-180, 180]."""
    lat = parse_float(latitude, "latitude")
    lon = parse_float(longitude, "longitude")

    if lat < -90.0 or lat > 90.0:
        raise ValueError("'latitude' must be between -90 and 90 degrees.")
    if lon < -180.0 or lon > 180.0:
        raise ValueError("'longitude' must be between -180 and 180 degrees.")

    return lat, lon


def haversine_distance_meters(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Calculate great-circle distance in meters between two GPS coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_METERS * c


def find_nearby_hazards(
    hazards: List[Any],
    user_lat: float,
    user_lon: float,
    radius_meters: float,
    limit: Optional[int] = None,
) -> List[Dict]:
    """Filter hazards within ``radius_meters`` and sort ascending by distance."""
    nearby: List[Dict] = []
    for hazard in hazards:
        dist = haversine_distance_meters(
            user_lat,
            user_lon,
            float(hazard.latitude),
            float(hazard.longitude),
        )
        if dist <= radius_meters:
            item = hazard.to_dict()
            item["distance_meters"] = round(dist, 2)
            nearby.append(item)

    nearby.sort(key=lambda h: h["distance_meters"])
    if limit is not None and limit > 0:
        return nearby[:limit]
    return nearby

