"""
Flask-SocketIO Gateway — The Bridge
====================================
Real-time WebSocket server that:
    1. Receives base64 video frames from the frontend
    2. Runs MediaPipe landmark extraction (Producer thread)
    3. Runs ML inference + HMM smoothing (Consumer thread)
    4. Pushes confirmed letters back via WebSocket

Uses the NEW MediaPipe Tasks Vision API (mp.tasks.python.vision)
since mp.solutions is removed in mediapipe>=0.10.33 on Python 3.14.

Architecture:
    ┌──────────────┐     Queue      ┌──────────────────┐
    │  Producer    │ ──────────────→│   Consumer        │
    │  (MediaPipe) │   thread-safe  │   (Inference +    │
    │              │                │    HMM Smoother)  │
    └──────────────┘                └──────────────────┘
           ↑                                  │
     base64 frame                      WebSocket push
      from client                      to client

Threading:
    - NO global variables. All shared state flows through
      queue.Queue (thread-safe FIFO).
    - Producer: decodes frame → MediaPipe → normalizer → enqueue features
    - Consumer: dequeue features → inference engine → emit prediction

Usage:
    python flask_gateway.py
"""
import base64
import json
import os
import queue
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit

from config import (
    FLASK_HOST,
    FLASK_PORT,
    FLASK_DEBUG,
    HAND_LANDMARKER_MODEL,
    MEDIAPIPE_CONFIG,
    STATIC_DIR,
    MOTION_LETTERS,
)
from normalizer import normalize_landmarks

# ─── MediaPipe Tasks API imports ─────────────────────────
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# ─── Flask App Setup ─────────────────────────────────────
app = Flask(
    __name__,
    static_folder=STATIC_DIR,
    template_folder=STATIC_DIR,
)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# ─── Thread-Safe Queue (No Global Mutable State) ────────
# Max size prevents unbounded memory growth if inference lags behind capture
_inference_queue = queue.Queue(maxsize=5)
_result_lock = threading.Lock()
_latest_result = {"label": "NOTHING", "confidence": 0.0, "is_confirmed": False}

# ─── Inference Engine (lazy-loaded) ──────────────────────
_engine = None
_engine_lock = threading.Lock()


def _get_engine():
    """Thread-safe lazy initialization of the inference engine."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from inference_engine import InferenceEngine
                _engine = InferenceEngine()
                print("[Gateway] InferenceEngine loaded successfully.")
    return _engine


# ─── MediaPipe Landmarker (one per thread via threading.local) ─
_mp_local = threading.local()
_frame_ts_lock = threading.Lock()
_frame_ts = [0]  # Mutable container for timestamp, protected by lock


def _get_landmarker():
    """Thread-local MediaPipe HandLandmarker instance."""
    if not hasattr(_mp_local, "landmarker"):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_MODEL),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=MEDIAPIPE_CONFIG["num_hands"],
            min_hand_detection_confidence=MEDIAPIPE_CONFIG["min_hand_detection_confidence"],
            min_hand_presence_confidence=MEDIAPIPE_CONFIG["min_hand_presence_confidence"],
            min_tracking_confidence=MEDIAPIPE_CONFIG["min_tracking_confidence"],
        )
        _mp_local.landmarker = HandLandmarker.create_from_options(options)
    return _mp_local.landmarker


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PRODUCER: Frame → MediaPipe → Normalized Features
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _process_frame_to_features(frame_bgr):
    """
    Producer function: extract landmarks from a BGR frame.

    Mathematical pipeline:
        1. Convert BGR → RGB for MediaPipe
        2. Detect hands (max 2)
        3. For each hand: wrist-centric normalization (63 features)
        4. Concatenate and pad (126 features total)

    Returns
    -------
    tuple : (feature_vector_126, all_landmarks_data) or (None, None)
    """
    landmarker = _get_landmarker()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # Increment timestamp (must be monotonically increasing for VIDEO mode)
    with _frame_ts_lock:
        _frame_ts[0] += 33  # ~30fps
        ts = _frame_ts[0]

    results = landmarker.detect_for_video(mp_image, ts)

    if not results.hand_landmarks or len(results.hand_landmarks) == 0:
        return None, None

    # Normalize all hands (up to MAX_HANDS) using process_hands helper
    from normalizer import process_hands
    features = process_hands(results.hand_landmarks, results.handedness)

    # Prepare all landmarks for frontend skeleton rendering
    all_landmarks_json = []
    for hand in results.hand_landmarks:
        all_landmarks_json.append([
            {"x": float(lm.x), "y": float(lm.y), "z": float(lm.z)}
            for lm in hand
        ])

    return features, all_landmarks_json


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CONSUMER: Features → Inference → Smoothed Prediction
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _consumer_loop():
    """
    Consumer thread: continuously dequeues feature vectors and runs inference.
    Results are stored in _latest_result (protected by _result_lock).
    """
    engine = _get_engine()
    print("[Consumer] Inference consumer thread started.")

    while True:
        try:
            features = _inference_queue.get(timeout=1.0)
            if features is None:
                continue

            result = engine.predict(features)

            with _result_lock:
                _latest_result.update(result)

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[Consumer] Error: {e}")
            continue


# Start consumer thread as daemon (exits when main thread exits)
_consumer_thread = threading.Thread(target=_consumer_loop, daemon=True)
_consumer_thread.start()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  WEBSOCKET HANDLERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@socketio.on("connect")
def handle_connect():
    print("[WebSocket] Client connected.")
    emit("status", {"message": "Connected to ASL Gateway", "ready": True})


@socketio.on("disconnect")
def handle_disconnect():
    print("[WebSocket] Client disconnected.")


@socketio.on("video_frame")
def handle_video_frame(data):
    """
    Receive a base64-encoded video frame from the frontend.
    Producer pipeline: decode → MediaPipe → normalize → enqueue.
    """
    try:
        # Decode base64 → BGR frame
        frame_data = data.get("frame", "")
        if "," in frame_data:
            frame_data = frame_data.split(",")[1]

        img_bytes = base64.b64decode(frame_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        # Producer: extract features
        features, landmarks = _process_frame_to_features(frame)

        response = {
            "hand_detected": features is not None,
            "landmarks": landmarks,
            "timestamp": time.time(),
        }

        if features is not None:
            # Enqueue for consumer (non-blocking: drop if queue full)
            try:
                _inference_queue.put_nowait(features)
            except queue.Full:
                pass  # Drop frame — consumer is behind

            # Attach latest inference result
            with _result_lock:
                response.update(_latest_result)

        emit("prediction", response)

    except Exception as e:
        emit("error", {"message": str(e)})


@socketio.on("reset")
def handle_reset():
    """Reset inference engine state (clear buffers)."""
    engine = _get_engine()
    engine.reset()
    emit("status", {"message": "Inference engine reset", "ready": True})


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HTTP ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route("/")
def index():
    """Serve the main dashboard."""
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/health")
def health():
    return {"status": "ok", "engine_loaded": _engine is not None}


@app.route("/api/metrics")
def metrics():
    """Serve training metrics JSON for the dashboard."""
    metrics_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "reports", "metrics.json"
    )
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            return json.load(f)
    return {"error": "No metrics found. Run trainer.py first."}, 404


# ─── Entry Point ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  ASL-to-Speech Gateway (MediaPipe Tasks API)")
    print(f"  WebSocket: ws://localhost:{FLASK_PORT}")
    print(f"  Dashboard: http://localhost:{FLASK_PORT}")
    print("=" * 60 + "\n")

    socketio.run(
        app,
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG,
        use_reloader=False,  # Reloader breaks threading
    )
