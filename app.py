from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import cv2
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from tams_inference import OUTPUT_DIR, ROOT, TamsPredictor


DEMO_PATH = OUTPUT_DIR / "client_demo.html"
REPORT_PATH = OUTPUT_DIR / "tams_v2_report.html"
ACTIVITY_DB = OUTPUT_DIR / "client_demo_activity.sqlite3"
MAX_VIDEO_BYTES = 100 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
VIDEO_SUFFIXES = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))

CV_METRICS = {
    "folds": 5,
    "f1_mean": 0.9664,
    "f1_ci_low": 0.9597,
    "f1_ci_high": 0.9731,
    "auc_mean": 0.9948,
    "auc_ci_low": 0.9924,
    "auc_ci_high": 0.9972,
}


class PredictionRequest(BaseModel):
    record_id: int = Field(ge=1)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _database() -> Generator[sqlite3.Connection, None, None]:
    ACTIVITY_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(ACTIVITY_DB, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def _initialize_database() -> None:
    with _database() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                label TEXT,
                confidence REAL,
                processing_ms REAL,
                created_at TEXT NOT NULL,
                details_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )


def _record_activity(
    event_type: str,
    summary: str,
    *,
    label: str | None = None,
    confidence: float | None = None,
    processing_ms: float | None = None,
    details: dict[str, Any] | None = None,
) -> int:
    with _database() as connection:
        cursor = connection.execute(
            """
            INSERT INTO activity
                (event_type, summary, label, confidence, processing_ms, created_at, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                summary,
                label,
                confidence,
                processing_ms,
                _now_utc(),
                json.dumps(details or {}),
            ),
        )
        return int(cursor.lastrowid)


def _read_activity(limit: int = 8) -> list[dict[str, Any]]:
    with _database() as connection:
        rows = connection.execute(
            """
            SELECT event_type, summary, label, confidence, processing_ms, created_at, details_json
            FROM activity
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "event_type": row["event_type"],
            "summary": row["summary"],
            "label": row["label"],
            "confidence": row["confidence"],
            "processing_ms": row["processing_ms"],
            "created_at": row["created_at"],
            "details": json.loads(row["details_json"]),
        }
        for row in rows
    ]


def _read_history(search: str, event_type: str, limit: int) -> list[dict[str, Any]]:
    conditions: list[str] = []
    parameters: list[Any] = []
    if event_type != "all":
        conditions.append("event_type = ?")
        parameters.append(event_type)
    if search:
        match = f"%{search}%"
        conditions.append(
            "(summary LIKE ? OR CAST(id AS TEXT) LIKE ? OR details_json LIKE ?)"
        )
        parameters.extend((match, match, match))
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    with _database() as connection:
        rows = connection.execute(
            f"""
            SELECT id, event_type, summary, label, confidence, processing_ms,
                   created_at, details_json
            FROM activity
            {where_clause}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*parameters, limit),
        ).fetchall()
    history = []
    for row in rows:
        details = json.loads(row["details_json"])
        record_id = details.get("record_id")
        if record_id is None and row["event_type"] == "prediction":
            summary_prefix = "Validation record #"
            if row["summary"].startswith(summary_prefix):
                try:
                    record_id = int(row["summary"][len(summary_prefix):].split()[0])
                except ValueError:
                    record_id = None
        history.append(
            {
                "analysis_id": int(row["id"]),
                "event_type": row["event_type"],
                "record_id": record_id,
                "filename": details.get("filename")
                or (
                    f"Validation record #{record_id}"
                    if record_id is not None
                    else "Video preview"
                ),
                "summary": row["summary"],
                "prediction_label": row["label"],
                "confidence": row["confidence"],
                "processing_ms": row["processing_ms"],
                "created_at": row["created_at"],
                "status": "Completed",
                "details": details,
            }
        )
    return history


def _activity_counts() -> dict[str, Any]:
    with _database() as connection:
        rows = connection.execute(
            """
            SELECT event_type, COUNT(*) AS count
            FROM activity
            GROUP BY event_type
            """
        ).fetchall()
        label_rows = connection.execute(
            """
            SELECT label, COUNT(*) AS count
            FROM activity
            WHERE event_type = 'prediction'
            GROUP BY label
            """
        ).fetchall()
    counts = {row["event_type"]: int(row["count"]) for row in rows}
    prediction_labels = {str(row["label"]): int(row["count"]) for row in label_rows}
    return {
        "predictions_run": counts.get("prediction", 0),
        "videos_inspected": counts.get("video_upload", 0),
        "predictions_by_fault_label": {
            label: prediction_labels.get(label, 0) for label in ("0", "1")
        },
    }


@asynccontextmanager
async def lifespan(application: FastAPI):
    _initialize_database()
    application.state.predictor = TamsPredictor()
    yield


app = FastAPI(
    title="TAMS Bicycle Fault Prediction Demo",
    description="Local demonstration app for the saved metadata-based TAMS_V2 model.",
    lifespan=lifespan,
)


def _predictor() -> TamsPredictor:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="The TAMS model is not ready. Restart the local demo and check its startup output.",
        )
    return predictor


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    if not DEMO_PATH.is_file():
        raise HTTPException(status_code=404, detail="Client demo HTML was not found.")
    return FileResponse(DEMO_PATH, media_type="text/html")


@app.get("/training-report", include_in_schema=False)
def training_report() -> FileResponse:
    if not REPORT_PATH.is_file():
        raise HTTPException(status_code=404, detail="The saved training report was not found.")
    return FileResponse(REPORT_PATH, media_type="text/html")


@app.get("/api/health")
def health() -> dict[str, str]:
    _predictor()
    return {"status": "ready", "model": "TAMS_V2", "inference_input": "metadata"}


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    predictor = _predictor()
    model = predictor.model
    weight_size_mb = (
        (ROOT / "Outputs" / "tams_v2_outputs" / "tams_v2_weights.pth").stat().st_size
        / 1_000_000
    )
    return {
        "dataset": predictor.preprocessor.summary,
        "activity": _activity_counts(),
        "recent_activity": _read_activity(),
        "validation": predictor.validation_metrics,
        "cross_validation": CV_METRICS,
        "model": {
            "name": predictor.config["model"],
            "input_features": len(predictor.config["feat_cols"]),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "weights_size_mb": round(weight_size_mb, 2),
            "labels": predictor.class_labels,
            "video_pixels_used": False,
        },
        "video": {
            "max_upload_bytes": MAX_VIDEO_BYTES,
            "supported_extensions": sorted(ALLOWED_VIDEO_EXTENSIONS),
            "inference_uses_video": False,
        },
    }


@app.get("/api/records")
def validation_records(
    search: str = Query(default="", max_length=100),
    limit: int = Query(default=40, ge=1, le=100),
) -> dict[str, Any]:
    predictor = _predictor()
    records = predictor.list_records(search=search, limit=limit)
    return {"records": records, "count": len(records)}


@app.get("/api/history")
def analysis_history(
    search: str = Query(default="", max_length=100),
    event_type: str = Query(default="all"),
    limit: int = Query(default=500, ge=1, le=5000),
) -> dict[str, Any]:
    if event_type not in {"all", "prediction", "video_upload"}:
        raise HTTPException(
            status_code=422,
            detail="Choose a supported history filter: all, prediction, or video_upload.",
        )
    items = _read_history(search.strip(), event_type, limit)
    return {"items": items, "count": len(items)}


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    predictor = _predictor()
    try:
        result = predictor.predict_record(request.record_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    result["model_version"] = predictor.config["model"]
    analysis_id = _record_activity(
        "prediction",
        f"Validation record #{result['record_id']} predicted as Fault label {result['predicted_label']}",
        label=result["predicted_label"],
        confidence=result["confidence"],
        processing_ms=result["inference_ms"],
        details={
            "record_id": result["record_id"],
            "actual_label": result["actual_label"],
            "correct": result["correct"],
            "metadata": result["metadata"],
            "prediction": result,
        },
    )
    result["analysis_id"] = analysis_id
    return result


@app.post("/api/video")
def inspect_video(video: UploadFile = File(...)) -> dict[str, Any]:
    filename = Path(video.filename or "").name
    extension = Path(filename).suffix.lower()
    if not filename or extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Choose a supported video file ({VIDEO_SUFFIXES}).",
        )

    total_bytes = 0
    frame_count = 0
    fps = 0.0
    duration_seconds = 0.0
    with tempfile.TemporaryDirectory(prefix="tams_video_") as temp_dir:
        temp_path = Path(temp_dir) / f"clip{extension}"
        with temp_path.open("wb") as target:
            while True:
                chunk = video.file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_VIDEO_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="This clip exceeds the 100 MB demo upload limit.",
                    )
                target.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The selected video file is empty.")

        capture = cv2.VideoCapture(str(temp_path))
        try:
            if not capture.isOpened():
                raise HTTPException(
                    status_code=415,
                    detail="This video could not be decoded. Try an MP4 or AVI file with a supported codec.",
                )
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            success, _ = capture.read()
            if not success or frame_count <= 0:
                raise HTTPException(
                    status_code=415,
                    detail="No readable video frames were found. Check the file and try again.",
                )
            duration_seconds = frame_count / fps if fps > 0 else 0.0
        finally:
            capture.release()

    upload_id = str(uuid.uuid4())
    details = {
        "upload_id": upload_id,
        "filename": filename,
        "file_size_bytes": total_bytes,
        "frame_count": frame_count,
        "fps": round(fps, 2),
        "duration_seconds": round(duration_seconds, 2),
    }
    analysis_id = _record_activity(
        "video_upload",
        f"Video preview inspected · {round(duration_seconds, 2)} seconds",
        details=details,
    )
    return {
        **details,
        "analysis_id": analysis_id,
        "filename": filename,
        "message": "Clip decoded for preview metadata only. The TAMS fault prediction uses selected crash metadata, not video pixels.",
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
