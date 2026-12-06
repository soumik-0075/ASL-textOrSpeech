"""
ASL Data Collector
==================
Captures hand landmarks via webcam + MediaPipe Tasks API, applies
wrist-centric normalization, and saves labeled samples to CSV.

Uses the NEW MediaPipe Tasks Vision API (mp.tasks.python.vision)
since mp.solutions is removed in mediapipe>=0.10.33 on Python 3.14.

Usage:
    python data_collector.py

Controls:
    - Press A-Z to set the current label
    - Press SPACE to set label to "SPACE"
    - Press BACKSPACE to set label to "DELETE"
    - Press 'n' to set label to "NOTHING"
    - Press 's' to start/stop recording
    - Press 'q' to quit and save
"""
import csv
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

from config import (
    DATA_DIR,
    DATASET_PATH,
    FEATURE_VECTOR_SIZE,
    HAND_LANDMARKER_MODEL,
    LABELS,
    MEDIAPIPE_CONFIG,
    SAMPLES_PER_LABEL,
)
from normalizer import normalize_landmarks

# ─── MediaPipe Tasks API imports ─────────────────────────
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# ─── Hand connection pairs for skeleton drawing ──────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),(0,5),(0,9),(0,13),
]


class DataCollector:
    """Producer: captures frames and extracts normalized landmark vectors."""

    def __init__(self):
        # Verify model file exists
        if not os.path.exists(HAND_LANDMARKER_MODEL):
            print(f"[ERROR] Hand landmarker model not found at:")
            print(f"        {HAND_LANDMARKER_MODEL}")
            print(f"        Download from: https://storage.googleapis.com/mediapipe-models/"
                  f"hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
            sys.exit(1)

        # MediaPipe Tasks API setup
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_MODEL),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=MEDIAPIPE_CONFIG["num_hands"],
            min_hand_detection_confidence=MEDIAPIPE_CONFIG["min_hand_detection_confidence"],
            min_hand_presence_confidence=MEDIAPIPE_CONFIG["min_hand_presence_confidence"],
            min_tracking_confidence=MEDIAPIPE_CONFIG["min_tracking_confidence"],
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.frame_timestamp_ms = 0

        # State
        self.current_label = "A"
        self.recording = False
        self.samples = []
        self.sample_counts = {label: 0 for label in LABELS}

        # Load existing data if present
        self._load_existing_counts()

    def _load_existing_counts(self):
        """Count existing samples per label from the dataset file."""
        if not os.path.exists(DATASET_PATH):
            return
        with open(DATASET_PATH, "r") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if row and row[0] in self.sample_counts:
                    self.sample_counts[row[0]] += 1

    def _process_frame(self, frame):
        """
        Run MediaPipe Tasks API on a BGR frame.
        Returns (annotated_frame, feature_vector_or_None).
        """
        # Convert BGR → RGB and wrap in MediaPipe Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Detect with timestamp (required for VIDEO mode)
        self.frame_timestamp_ms += 33  # ~30fps
        results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)

        feature_vector = None

        if results.hand_landmarks and len(results.hand_landmarks) > 0:
            # Draw skeletons for all detected hands
            for hand in results.hand_landmarks:
                self._draw_skeleton(frame, hand)

            # Extract normalized 126-D vector
            from normalizer import process_hands
            feature_vector = process_hands(results.hand_landmarks)

        return frame, feature_vector

    def _draw_skeleton(self, frame, hand_landmarks):
        """Draw hand skeleton on the frame using landmark coordinates."""
        h, w = frame.shape[:2]

        # Draw connections
        for (i, j) in HAND_CONNECTIONS:
            if i < len(hand_landmarks) and j < len(hand_landmarks):
                pt1 = (int(hand_landmarks[i].x * w), int(hand_landmarks[i].y * h))
                pt2 = (int(hand_landmarks[j].x * w), int(hand_landmarks[j].y * h))
                cv2.line(frame, pt1, pt2, (0, 255, 128), 2)

        # Draw landmark points
        for idx, lm in enumerate(hand_landmarks):
            px, py = int(lm.x * w), int(lm.y * h)
            color = (0, 0, 255) if idx == 0 else (0, 200, 255)  # Red for wrist
            radius = 5 if idx == 0 else 3
            cv2.circle(frame, (px, py), radius, color, -1)

    def _draw_hud(self, frame):
        """Overlay status information on the frame."""
        h, w = frame.shape[:2]
        status_color = (0, 255, 0) if self.recording else (0, 0, 255)
        status_text = "REC" if self.recording else "PAUSED"

        # Background bar
        cv2.rectangle(frame, (0, 0), (w, 80), (20, 20, 20), -1)

        # Label + status
        cv2.putText(
            frame, f"CLASS: {self.current_label}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2
        )
        cv2.putText(
            frame, status_text,
            (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2
        )

        # Sample count
        count = self.sample_counts[self.current_label]
        cv2.putText(
            frame, f"Samples: {count}/{SAMPLES_PER_LABEL} [126-D]",
            (w - 380, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2
        )

        # Progress bar
        progress = min(count / SAMPLES_PER_LABEL, 1.0)
        bar_w = 260
        cv2.rectangle(frame, (w - 280, 45), (w - 280 + bar_w, 65), (60, 60, 60), -1)
        cv2.rectangle(
            frame, (w - 280, 45),
            (w - 280 + int(bar_w * progress), 65),
            (0, 255, 100), -1
        )

        return frame

    def _handle_key(self, key):
        """Process keyboard input. Returns False to quit."""
        if key == ord("q"):
            return False
        elif key == ord("s"):
            self.recording = not self.recording
            state = "STARTED" if self.recording else "PAUSED"
            print(f"[Collector] Recording {state} for label: {self.current_label}")
        elif key == ord("n"):
            self.current_label = "NOTHING"
            print(f"[Collector] Label set to: NOTHING")
        elif key == 8 or key == 127:  # Backspace
            self.current_label = "DELETE"
            print(f"[Collector] Label set to: DELETE")
        elif key == 32:  # Space
            self.current_label = "SPACE"
            print(f"[Collector] Label set to: SPACE")
        elif 65 <= key <= 90 or 97 <= key <= 122:  # A-Z or a-z
            self.current_label = chr(key).upper()
            print(f"[Collector] Label set to: {self.current_label}")
        elif 48 <= key <= 57:  # 0-9
            self.current_label = chr(key)
            print(f"[Collector] Label set to: {self.current_label}")
        return True

    def _save_to_csv(self):
        """Append collected samples to the dataset CSV."""
        if not self.samples:
            print("[Collector] No new samples to save.")
            return

        file_exists = os.path.exists(DATASET_PATH)
        with open(DATASET_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                header = ["label"] + [f"f{i}" for i in range(FEATURE_VECTOR_SIZE)]
                writer.writerow(header)
            for label, features in self.samples:
                writer.writerow([label] + features.tolist())

        print(f"[Collector] Saved {len(self.samples)} samples to {DATASET_PATH}")
        self.samples = []

    def run(self):
        """Main capture loop."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam.")
            sys.exit(1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("=" * 60)
        print("  ASL Data Collector (126-D Double-Hand Mode)")
        print("  Keys: A-Z/0-9=label | S=start/stop | N=nothing | Space=space | Q=quit")
        print("=" * 60)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)  # Mirror
                frame, features = self._process_frame(frame)
                frame = self._draw_hud(frame)

                # Record if active and hand detected
                if self.recording and features is not None:
                    self.samples.append((self.current_label, features))
                    self.sample_counts[self.current_label] += 1

                    # Auto-save every 50 samples
                    if len(self.samples) >= 50:
                        self._save_to_csv()

                cv2.imshow("ASL Data Collector", frame)

                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self._handle_key(key):
                    break

        finally:
            self._save_to_csv()
            cap.release()
            cv2.destroyAllWindows()
            self.landmarker.close()
            print("[Collector] Shutdown complete.")


if __name__ == "__main__":
    collector = DataCollector()
    collector.run()
