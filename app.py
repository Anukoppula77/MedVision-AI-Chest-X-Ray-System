"""Flask application entry point and REST API for MedVision AI."""

from __future__ import annotations

import uuid
from datetime import date
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from config import Config
from medvision.cnn_model import ChestXRayAnalyzer
from medvision.database import Database
from medvision.progression import build_patient_progression_timeline
from medvision.report_generator import ClinicalReportGenerator
from medvision.sample_data import seed_demo_data
from medvision.service import MedVisionService


def _allowed_file(filename: str, allowed: tuple[str, ...]) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def create_app(config_cls: type[Config] = Config) -> Flask:
    """Create and configure the MedVision AI Flask application."""
    config_cls.ensure_directories()

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["SECRET_KEY"] = config_cls.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config_cls.MAX_CONTENT_LENGTH

    db = Database(config_cls.DATABASE_PATH)
    analyzer = ChestXRayAnalyzer(
        weights_path=config_cls.MODEL_WEIGHTS_PATH,
        allow_download=config_cls.ALLOW_PRETRAINED_DOWNLOAD,
    )
    report_generator = ClinicalReportGenerator(
        api_key=config_cls.OPENAI_API_KEY,
        model=config_cls.OPENAI_MODEL,
        base_url=config_cls.OPENAI_BASE_URL,
    )
    service = MedVisionService(
        db=db,
        analyzer=analyzer,
        report_generator=report_generator,
        config=config_cls,
    )

    if config_cls.AUTO_SEED_DEMO:
        seed_demo_data(service, config=config_cls)

    app.extensions["medvision_db"] = db
    app.extensions["medvision_service"] = service

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_mode": analyzer.model_mode,
                    "is_clinically_calibrated": analyzer.is_clinically_calibrated,
                    "llm_configured": bool(config_cls.OPENAI_API_KEY),
                    "llm_model": config_cls.OPENAI_MODEL if config_cls.OPENAI_API_KEY else "local_clinical_engine",
                }
            ),
            200,
        )

    @app.get("/api/patients")
    def list_patients() -> tuple[Any, int]:
        return jsonify({"patients": db.list_patients()}), 200

    @app.post("/api/patients")
    def create_patient() -> tuple[Any, int]:
        payload = request.get_json(silent=True) or {}
        mrn = str(payload.get("mrn", "")).strip()
        full_name = str(payload.get("full_name", "")).strip()
        sex = str(payload.get("sex", "Other")).strip() or "Other"
        clinical_history = str(payload.get("clinical_history", "")).strip()

        try:
            age = int(payload.get("age", 0))
        except (TypeError, ValueError):
            return jsonify({"error": "Valid integer age is required."}), 400

        if not mrn or not full_name or age <= 0 or age > 125:
            return jsonify({"error": "MRN, full_name, and realistic age (1-125) are required."}), 400

        if db.get_patient_by_mrn(mrn):
            return jsonify({"error": f"Patient with MRN '{mrn}' already exists."}), 409

        patient = db.create_patient(
            mrn=mrn,
            full_name=full_name,
            age=age,
            sex=sex,
            clinical_history=clinical_history,
        )
        return jsonify({"patient": patient}), 201

    @app.get("/api/patients/<patient_id>/studies")
    def get_patient_studies(patient_id: str) -> tuple[Any, int]:
        patient = db.get_patient(patient_id)
        if not patient:
            return jsonify({"error": "Patient not found."}), 404
        studies = db.list_patient_studies(patient_id)
        return jsonify({"patient": patient, "studies": studies}), 200

    @app.get("/api/patients/<patient_id>/progression")
    def get_patient_progression(patient_id: str) -> tuple[Any, int]:
        patient = db.get_patient(patient_id)
        if not patient:
            return jsonify({"error": "Patient not found."}), 404
        studies = db.list_patient_studies(patient_id)
        timeline = build_patient_progression_timeline(studies)
        return jsonify({"patient": patient, "progression": timeline}), 200

    @app.post("/api/analyze")
    def analyze_xray() -> tuple[Any, int]:
        if "xray_image" not in request.files:
            return jsonify({"error": "Missing 'xray_image' file upload."}), 400

        file = request.files["xray_image"]
        if not file or not file.filename:
            return jsonify({"error": "No file selected."}), 400
        if not _allowed_file(file.filename, config_cls.ALLOWED_EXTENSIONS):
            return (
                jsonify(
                    {
                        "error": f"Unsupported file format. Allowed: {', '.join(config_cls.ALLOWED_EXTENSIONS)}"
                    }
                ),
                400,
            )

        patient_id = (request.form.get("patient_id") or "").strip()
        if not patient_id or not db.get_patient(patient_id):
            return jsonify({"error": "Valid patient_id is required."}), 400

        study_date = (request.form.get("study_date") or "").strip() or date.today().isoformat()
        view_position = (request.form.get("view_position") or "PA").strip().upper()
        clinical_indication = (request.form.get("clinical_indication") or "").strip()

        study_id = str(uuid.uuid4())
        safe_name = secure_filename(file.filename)
        ext = Path(safe_name).suffix.lower() or ".png"
        upload_path = config_cls.UPLOAD_FOLDER / f"{study_id}{ext}"
        file.save(upload_path)

        try:
            result = service.run_study_analysis(
                patient_id=patient_id,
                image_path=upload_path,
                study_date=study_date,
                view_position=view_position,
                clinical_indication=clinical_indication,
                study_id=study_id,
            )
            return jsonify(result), 201
        except Exception as exc:
            return jsonify({"error": f"Failed to analyze chest X-ray: {exc}"}), 500

    @app.get("/api/studies/<study_id>")
    def get_study_detail(study_id: str) -> tuple[Any, int]:
        study = db.get_study(study_id)
        if not study:
            return jsonify({"error": "Study not found."}), 404
        report = db.get_report_by_study(study_id)
        patient = db.get_patient(study["patient_id"])
        return jsonify({"patient": patient, "study": study, "report": report}), 200

    @app.patch("/api/reports/<report_id>/status")
    def update_report_status(report_id: str) -> tuple[Any, int]:
        payload = request.get_json(silent=True) or {}
        status = str(payload.get("status", "")).strip()
        allowed_statuses = {
            "Draft - Pending Radiologist Review",
            "Signed & Verified by Radiologist",
            "Addendum Requested",
        }
        if status not in allowed_statuses:
            return jsonify({"error": f"Invalid status. Choose from: {sorted(allowed_statuses)}"}), 400
        updated = db.update_report_status(report_id, status)
        if not updated:
            return jsonify({"error": "Report not found."}), 404
        return jsonify({"report": updated}), 200

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=True)
