"""AI inference endpoint connecting mobile camera frames to sidewalk_ai YOLO."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from services.ai_inference_service import (
    ModelLoadError,
    ai_inference_service,
    decode_base64_image,
)

detect_bp = Blueprint("detect", __name__, url_prefix="/api")


@detect_bp.route("/detect/status", methods=["GET"])
def detection_engine_status():
    """Report YOLO model load status (attempts lazy load when ?load=true)."""
    if request.args.get("load", "").lower() == "true":
        try:
            ai_inference_service.ensure_loaded()
        except ModelLoadError as exc:
            return jsonify({"loaded": False, "error": str(exc)}), 503
    return jsonify(ai_inference_service.get_status()), 200


@detect_bp.route("/detect", methods=["POST"])
def detect_obstacles():
    """Run YOLO sidewalk hazard detection on an uploaded camera frame."""
    conf_raw = request.args.get("conf")
    conf_threshold = None
    if conf_raw is not None:
        try:
            conf_threshold = float(conf_raw)
        except ValueError:
            return jsonify({"error": "'conf' query parameter must be numeric."}), 400

    try:
        if "image" in request.files:
            image_bytes = request.files["image"].read()
        elif request.is_json:
            payload = request.get_json(silent=True) or {}
            b64 = payload.get("image_base64")
            if not isinstance(b64, str) or not b64.strip():
                return jsonify({"error": "'image_base64' field is required in JSON."}), 400
            image_bytes = decode_base64_image(b64)
            if conf_threshold is None and "conf" in payload:
                conf_threshold = float(payload["conf"])
        else:
            return (
                jsonify(
                    {
                        "error": "Provide multipart file 'image' or JSON body with 'image_base64'."
                    }
                ),
                400,
            )

        detections, width, height = ai_inference_service.analyze_image_bytes(
            image_bytes=image_bytes,
            conf_threshold=conf_threshold,
        )
        return (
            jsonify(
                {
                    "count": len(detections),
                    "frame_width": width,
                    "frame_height": height,
                    "detections": detections,
                }
            ),
            200,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except ModelLoadError as exc:
        return jsonify({"error": str(exc)}), 503
