"""
AttendAI Flask Server
Serves the web UI and handles:
  - /api/register        → capture & save face photos
  - /api/train           → train LBPH model
  - /api/students        → list registered students
  - /api/session/start   → start attendance session
  - /api/session/status  → live session state
  - /api/session/end     → finalize + export
  - /video_feed          → MJPEG camera stream
  - /api/delete_student  → remove from dataset
"""

import cv2
import numpy as np
import threading
import time
import base64
import json
import uuid
import os
from datetime import datetime
from pathlib import Path
from flask import Flask, Response, jsonify, request, send_from_directory

import face_engine as fe

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

# ── Camera State ───────────────────────────────────────────────────────────
camera_lock = threading.Lock()
_camera = None
_camera_active = False
_latest_frame = None
_frame_lock = threading.Lock()

# ── Session State ──────────────────────────────────────────────────────────
_session: fe.AttendanceSession | None = None
_session_lock = threading.Lock()
_recognition_results = []

# ── Camera Management ──────────────────────────────────────────────────────

def get_camera():
    global _camera, _camera_active
    with camera_lock:
        if _camera is None or not _camera.isOpened():
            _camera = cv2.VideoCapture(0)
            _camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            _camera.set(cv2.CAP_PROP_FPS, 15)
            _camera_active = _camera.isOpened()
        return _camera if _camera_active else None


def release_camera():
    global _camera, _camera_active
    with camera_lock:
        if _camera is not None:
            _camera.release()
            _camera = None
        _camera_active = False


def camera_capture_thread():
    """Background thread: continuously reads frames, runs recognition if session active."""
    global _latest_frame, _recognition_results, _session
    while True:
        cam = get_camera()
        if cam is None:
            time.sleep(0.1)
            continue
        ret, frame = cam.read()
        if not ret:
            time.sleep(0.05)
            continue

        with _frame_lock:
            _latest_frame = frame.copy()

        # Run recognition if session is active
        with _session_lock:
            active_session = _session

        if active_session and not active_session.finalized:
            results = fe.recognize_frame(frame)
            active_session.update(results)
            _recognition_results = results
        else:
            _recognition_results = []

        time.sleep(1.0 / 15)  # ~15 fps capture


def draw_annotations(frame: np.ndarray, recognitions: list[dict]) -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    annotated = frame.copy()
    for r in recognitions:
        x, y, w, h = r["bbox"]
        if r["known"]:
            color = (34, 197, 94)    # green
            label = f"{r['name'].split()[0]}  {r['confidence']:.0f}%"
        else:
            color = (167, 139, 250)  # purple
            label = f"Unknown  {r['confidence']:.0f}%"

        # Box
        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
        # Label background
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x, y-lh-10), (x+lw+8, y), color, -1)
        cv2.putText(annotated, label, (x+4, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return annotated


def generate_mjpeg():
    """MJPEG stream generator for /video_feed."""
    while True:
        with _frame_lock:
            frame = _latest_frame.copy() if _latest_frame is not None else None

        if frame is None:
            # Placeholder frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera initializing...", (160, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)

        annotated = draw_annotations(frame, _recognition_results)

        # Timestamp overlay
        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(annotated, ts, (10, annotated.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)

        ret, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ret:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
        time.sleep(1.0 / 20)


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("templates", "index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/camera/snapshot")
def camera_snapshot():
    """Return base64 JPEG snapshot for registration preview."""
    with _frame_lock:
        frame = _latest_frame.copy() if _latest_frame is not None else None
    if frame is None:
        return jsonify({"success": False, "message": "Camera not available"})
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jsonify({"success": True, "image": base64.b64encode(buf).decode()})


@app.route("/api/students")
def list_students():
    students = fe.get_all_students()
    return jsonify({"success": True, "students": students})


@app.route("/api/register", methods=["POST"])
def register_student():
    """
    Register a face photo for a student.
    Body: {student_id, name} — uses current camera frame.
    Call multiple times to build up the dataset.
    """
    data = request.json or {}
    student_id = data.get("student_id", "").strip().upper()
    name = data.get("name", "").strip()

    if not student_id or not name:
        return jsonify({"success": False, "message": "student_id and name are required"})

    with _frame_lock:
        frame = _latest_frame.copy() if _latest_frame is not None else None
    if frame is None:
        return jsonify({"success": False, "message": "Camera not available"})

    result = fe.save_face_photo(student_id, name, frame)
    return jsonify(result)


@app.route("/api/train", methods=["POST"])
def train():
    result = fe.train_model()
    return jsonify(result)


@app.route("/api/delete_student", methods=["POST"])
def delete_student():
    data = request.json or {}
    student_id = data.get("student_id", "").strip().upper()
    if not student_id:
        return jsonify({"success": False, "message": "student_id required"})
    student_dir = fe.DATASET_DIR / student_id
    if not student_dir.exists():
        return jsonify({"success": False, "message": "Student not found"})
    import shutil
    shutil.rmtree(student_dir)
    # Retrain
    fe.load_model() or fe.train_model()
    return jsonify({"success": True, "message": f"Deleted {student_id}"})


@app.route("/api/session/start", methods=["POST"])
def start_session():
    global _session
    data = request.json or {}
    subject = data.get("subject", "Unknown Subject")
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    with _session_lock:
        _session = fe.AttendanceSession(session_id, subject)
    return jsonify({"success": True, "session_id": session_id})


@app.route("/api/session/status")
def session_status():
    with _session_lock:
        s = _session
    if s is None:
        return jsonify({"active": False})

    all_students = fe.get_all_students()
    summary = s.get_summary(all_students)

    present = sum(1 for st in summary["students"] if st["status"] == "present")
    partial = sum(1 for st in summary["students"] if st["status"] == "partial")
    absent = sum(1 for st in summary["students"] if st["status"] == "absent")

    return jsonify({
        "active": True,
        "finalized": s.finalized,
        "session_id": s.session_id,
        "subject": s.subject,
        "frame_count": s.frame_count,
        "unknown_count": s.unknown_count,
        "present": present,
        "partial": partial,
        "absent": absent,
        "total": len(all_students),
        "students": summary["students"],
        "live_faces": len(_recognition_results),
        "live_recognitions": _recognition_results
    })


@app.route("/api/session/end", methods=["POST"])
def end_session():
    global _session
    with _session_lock:
        s = _session
    if s is None:
        return jsonify({"success": False, "message": "No active session"})

    s.finalized = True
    all_students = fe.get_all_students()
    summary = s.get_summary(all_students)
    csv_data = s.export_csv(all_students)

    # Save to file
    record_path = fe.RECORDS_DIR / f"{s.session_id}_{s.subject.replace(' ','_')}.csv"
    with open(record_path, "w") as f:
        f.write(csv_data)

    summary_path = fe.RECORDS_DIR / f"{s.session_id}_{s.subject.replace(' ','_')}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return jsonify({"success": True, "summary": summary, "csv": csv_data, "saved_to": str(record_path)})


@app.route("/api/records")
def list_records():
    records = []
    for f in sorted(fe.RECORDS_DIR.glob("*.json"), reverse=True):
        with open(f) as fp:
            records.append(json.load(fp))
    return jsonify({"success": True, "records": records[:20]})


@app.route("/api/model/status")
def model_status():
    return jsonify({
        "trained": fe.model_trained,
        "student_count": len(fe.label_map),
        "students": list(fe.label_map.values())
    })


# ── Startup ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Start camera capture thread
    t = threading.Thread(target=camera_capture_thread, daemon=True)
    t.start()
    print("\n" + "="*55)
    print("  AttendAI is running!")
    print("  Open your browser at: http://localhost:5000")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
