"""REST API endpoints for reporting, querying, and managing sidewalk hazards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hmac
from typing import Any, Optional, Tuple

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy.exc import SQLAlchemyError

from database import get_session
from models import Hazard
from services.location_service import (
    find_nearby_hazards,
    haversine_distance_meters,
    parse_float,
    validate_gps_coordinates,
)

hazards_bp = Blueprint("hazards", __name__, url_prefix="/api")

ALLOWED_STATUS_VALUES = {"active", "resolved", "unverified"}


def _normalize_hazard_type(raw_type: Any) -> str:
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise ValueError("'hazard_type' is required and must be a non-empty string.")

    cleaned = raw_type.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = current_app.config.get("HAZARD_TYPE_ALIASES", {})
    # Check both underscore and space forms against aliases
    space_form = raw_type.strip().lower()
    if space_form in aliases:
        cleaned = aliases[space_form]
    elif cleaned in aliases:
        cleaned = aliases[cleaned]

    allowed = current_app.config.get("ALLOWED_HAZARD_TYPES", set())
    if allowed and cleaned not in allowed:
        raise ValueError(
            f"Unsupported hazard_type '{raw_type}'. Allowed types: {sorted(allowed)}"
        )
    return cleaned


def _parse_confidence(raw_conf: Any) -> float:
    conf = parse_float(raw_conf, "confidence")
    if conf < 0.0 or conf > 1.0:
        raise ValueError("'confidence' must be between 0.0 and 1.0.")
    return conf


def _parse_timestamp(raw_ts: Any) -> datetime:
    if raw_ts is None or raw_ts == "":
        return datetime.now(timezone.utc)
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        # Support epoch milliseconds or seconds
        ts_val = float(raw_ts)
        if ts_val > 1e12:
            ts_val /= 1000.0
        return datetime.fromtimestamp(ts_val, tz=timezone.utc)
    if isinstance(raw_ts, str):
        normalized = raw_ts.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(normalized)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError as exc:
            raise ValueError("'timestamp' must be a valid ISO-8601 datetime string.") from exc
    raise ValueError("'timestamp' must be an ISO-8601 string or epoch timestamp.")


def _extract_admin_token() -> Optional[str]:
    header_key = request.headers.get("X-Admin-Key")
    if header_key:
        return header_key.strip()
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return None


def _is_authorized_admin() -> Tuple[bool, int, str]:
    expected = str(current_app.config.get("ADMIN_API_KEY", ""))
    provided = _extract_admin_token()
    if not provided:
        return False, 401, "Authorization required. Provide X-Admin-Key or Bearer token."
    if not expected or not hmac.compare_digest(provided, expected):
        return False, 403, "Forbidden: invalid authorization credentials."
    return True, 200, ""


@hazards_bp.route("/health", methods=["GET"])
def health_check():
    """Simple service readiness check."""
    return jsonify({"status": "ok", "service": "sidewalk-ai-backend"}), 200


@hazards_bp.route("/hazards", methods=["POST"])
def create_hazard():
    """Report a detected sidewalk hazard with GPS coordinates."""
    if not request.is_json:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Malformed JSON payload."}), 400

    try:
        raw_type = payload.get("hazard_type") or payload.get("objectName") or payload.get("class_name")
        hazard_type = _normalize_hazard_type(raw_type)
        latitude, longitude = validate_gps_coordinates(
            payload.get("latitude"),
            payload.get("longitude"),
        )
        confidence = _parse_confidence(payload.get("confidence"))
        raw_ts = payload.get("timestamp") or payload.get("reported_at")
        reported_at = _parse_timestamp(raw_ts)

        raw_desc = payload.get("description", "")
        if raw_desc is None:
            raw_desc = ""
        if not isinstance(raw_desc, str):
            raise ValueError("'description' must be a string.")
        description = raw_desc.strip()[:500]

        status = str(payload.get("status", "active")).strip().lower()
        if status not in ALLOWED_STATUS_VALUES:
            raise ValueError(f"'status' must be one of {sorted(ALLOWED_STATUS_VALUES)}.")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    db = get_session()
    try:
        # Duplicate avoidance: check active hazards of same type reported recently nearby
        dup_radius = float(current_app.config.get("DUPLICATE_RADIUS_METERS", 15.0))
        dup_window = int(current_app.config.get("DUPLICATE_WINDOW_SECONDS", 600))
        cutoff = reported_at - timedelta(seconds=dup_window)

        recent_candidates = (
            db.query(Hazard)
            .filter(
                Hazard.hazard_type == hazard_type,
                Hazard.status == "active",
                Hazard.reported_at >= cutoff,
            )
            .all()
        )
        for existing in recent_candidates:
            dist = haversine_distance_meters(
                latitude, longitude, existing.latitude, existing.longitude
            )
            if dist <= dup_radius:
                if confidence > existing.confidence:
                    existing.confidence = confidence
                if description and not existing.description:
                    existing.description = description
                existing.reported_at = max(existing.reported_at.replace(tzinfo=timezone.utc), reported_at)
                db.commit()
                db.refresh(existing)
                return (
                    jsonify(
                        {
                            "message": "Duplicate nearby hazard merged with existing report.",
                            "duplicate": True,
                            "hazard": existing.to_dict(),
                        }
                    ),
                    200,
                )

        hazard = Hazard(
            hazard_type=hazard_type,
            latitude=latitude,
            longitude=longitude,
            confidence=confidence,
            description=description,
            reported_at=reported_at,
            status=status,
        )
        db.add(hazard)
        db.commit()
        db.refresh(hazard)
        return (
            jsonify(
                {
                    "message": "Hazard reported successfully.",
                    "duplicate": False,
                    "hazard": hazard.to_dict(),
                }
            ),
            201,
        )
    except SQLAlchemyError:
        db.rollback()
        return jsonify({"error": "Database error while storing hazard report."}), 500


@hazards_bp.route("/hazards", methods=["GET"])
def list_hazards():
    """Retrieve all reported hazards, optionally filtered by status or hazard_type."""
    status_filter = request.args.get("status")
    type_filter = request.args.get("hazard_type")

    db = get_session()
    try:
        query = db.query(Hazard)
        if status_filter:
            query = query.filter(Hazard.status == status_filter.strip().lower())
        if type_filter:
            query = query.filter(Hazard.hazard_type == type_filter.strip().lower())

        records = query.order_by(Hazard.reported_at.desc(), Hazard.id.desc()).all()
        items = [record.to_dict() for record in records]
        return jsonify({"count": len(items), "hazards": items}), 200
    except SQLAlchemyError:
        return jsonify({"error": "Database error while retrieving hazards."}), 500


@hazards_bp.route("/hazards/nearby", methods=["GET"])
def get_nearby_hazards():
    """Retrieve active hazards near a GPS location sorted by distance."""
    raw_lat = request.args.get("latitude") or request.args.get("lat")
    raw_lon = request.args.get("longitude") or request.args.get("lon")
    raw_radius = request.args.get("radius")

    try:
        user_lat, user_lon = validate_gps_coordinates(raw_lat, raw_lon)
        default_r = float(current_app.config.get("DEFAULT_RADIUS_METERS", 500.0))
        max_r = float(current_app.config.get("MAX_RADIUS_METERS", 25000.0))
        if raw_radius is None or raw_radius == "":
            radius_m = default_r
        else:
            radius_m = parse_float(raw_radius, "radius")
            if radius_m <= 0.0 or radius_m > max_r:
                raise ValueError(f"'radius' must be > 0 and <= {int(max_r)} meters.")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    db = get_session()
    try:
        active_hazards = db.query(Hazard).filter(Hazard.status == "active").all()
        nearby = find_nearby_hazards(
            hazards=active_hazards,
            user_lat=user_lat,
            user_lon=user_lon,
            radius_meters=radius_m,
        )
        return (
            jsonify(
                {
                    "count": len(nearby),
                    "center": {"latitude": user_lat, "longitude": user_lon},
                    "radius_meters": radius_m,
                    "hazards": nearby,
                }
            ),
            200,
        )
    except SQLAlchemyError:
        return jsonify({"error": "Database error while searching nearby hazards."}), 500


@hazards_bp.route("/hazards/<int:hazard_id>", methods=["GET"])
def get_hazard_by_id(hazard_id: int):
    """Retrieve a single hazard report by ID."""
    db = get_session()
    try:
        hazard = db.get(Hazard, hazard_id)
        if hazard is None:
            return jsonify({"error": f"Hazard with id {hazard_id} not found."}), 404
        return jsonify({"hazard": hazard.to_dict()}), 200
    except SQLAlchemyError:
        return jsonify({"error": "Database error while fetching hazard."}), 500


@hazards_bp.route("/hazards/<int:hazard_id>", methods=["DELETE"])
def delete_hazard(hazard_id: int):
    """Delete a hazard report when authorized via admin token."""
    authorized, status_code, message = _is_authorized_admin()
    if not authorized:
        return jsonify({"error": message}), status_code

    db = get_session()
    try:
        hazard = db.get(Hazard, hazard_id)
        if hazard is None:
            return jsonify({"error": f"Hazard with id {hazard_id} not found."}), 404
        db.delete(hazard)
        db.commit()
        return jsonify({"message": f"Hazard {hazard_id} deleted successfully."}), 200
    except SQLAlchemyError:
        db.rollback()
        return jsonify({"error": "Database error while deleting hazard."}), 500

