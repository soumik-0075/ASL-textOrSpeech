"""
ASL Inference Engine
====================
Loads the trained SVM + RF ensemble and provides real-time prediction
on 63-feature normalized landmark vectors.

Features:
    - Soft-voting ensemble (SVM + RF probability averaging)
    - Debounce buffer (mode of last N predictions)
    - Confidence thresholding
    - HMM temporal smoothing via Viterbi

Usage:
    engine = InferenceEngine()
    label, confidence = engine.predict(feature_vector_63)
"""
import os
from collections import Counter

import joblib
import numpy as np

from config import (
    CONFIDENCE_THRESHOLD,
    DEBOUNCE_BUFFER_SIZE,
    MODEL_DIR,
)
from hmm_smoother import HMMSmoother


class InferenceEngine:
    """
    Consumer: takes normalized 63-feature vectors -> predicted ASL letter.
    Uses ensemble voting + debounce buffer + HMM smoothing.
    """

    def __init__(self):
        self._load_models()
        self.labels = self.le.classes_.tolist()

        # Debounce buffer — stores last N raw predictions
        self.buffer = []
        self.buffer_size = DEBOUNCE_BUFFER_SIZE

        # HMM smoother
        self.hmm = HMMSmoother(self.labels, self_transition_prob=0.85, window_size=5)

        # Track state
        self.last_confirmed = None
        self.frame_count = 0

    def _load_models(self):
        """Load pre-trained models from disk."""
        svm_path = os.path.join(MODEL_DIR, "svm_model.pkl")
        rf_path = os.path.join(MODEL_DIR, "rf_model.pkl")
        le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")

        for path, name in [(svm_path, "SVM"), (rf_path, "RF"), (le_path, "LabelEncoder")]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"[InferenceEngine] {name} model not found at {path}. "
                    "Run trainer.py first."
                )

        self.svm = joblib.load(svm_path)
        self.rf = joblib.load(rf_path)
        self.le = joblib.load(le_path)
        print(f"[InferenceEngine] Models loaded: {len(self.le.classes_)} classes")

    def _ensemble_predict(self, features):
        """
        Soft-voting ensemble prediction.

        Returns
        -------
        tuple : (predicted_index, confidence, label)
        """
        features_2d = features.reshape(1, -1)

        svm_proba = self.svm.predict_proba(features_2d)[0]
        rf_proba = self.rf.predict_proba(features_2d)[0]

        # Average probabilities (soft voting)
        avg_proba = (svm_proba + rf_proba) / 2.0
        pred_idx = int(np.argmax(avg_proba))
        confidence = float(avg_proba[pred_idx])

        label = self.le.inverse_transform([pred_idx])[0]
        return pred_idx, confidence, label

    def _debounce(self, label):
        """
        Mode filter: returns the most frequent label in the last N frames.
        Prevents single-frame glitches from propagating.
        """
        self.buffer.append(label)
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)

        counter = Counter(self.buffer)
        mode_label, mode_count = counter.most_common(1)[0]
        return mode_label

    def predict(self, features):
        """
        Full inference pipeline on a single 63-feature vector.

        Parameters
        ----------
        features : np.ndarray of shape (63,)
            Wrist-centric normalized landmark features.

        Returns
        -------
        dict : {
            "label": str,           # Final smoothed prediction
            "raw_label": str,       # Raw ensemble prediction
            "confidence": float,    # Ensemble confidence
            "debounced": str,       # After debounce buffer
            "is_confirmed": bool,   # Whether confidence exceeds threshold
            "frame": int,           # Frame counter
        }
        """
        self.frame_count += 1

        # Step 1: Ensemble prediction
        pred_idx, confidence, raw_label = self._ensemble_predict(features)

        # Step 2: Confidence gate
        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "label": self.last_confirmed or "NOTHING",
                "raw_label": raw_label,
                "confidence": confidence,
                "debounced": raw_label,
                "is_confirmed": False,
                "frame": self.frame_count,
            }

        # Step 3: Debounce buffer (mode filter)
        debounced = self._debounce(raw_label)

        # Step 4: HMM temporal smoothing
        smoothed_label, smoothed_idx = self.hmm.smooth(pred_idx, confidence)

        self.last_confirmed = smoothed_label

        return {
            "label": smoothed_label,
            "raw_label": raw_label,
            "confidence": confidence,
            "debounced": debounced,
            "is_confirmed": True,
            "frame": self.frame_count,
        }

    def reset(self):
        """Reset all internal state."""
        self.buffer.clear()
        self.hmm.reset()
        self.last_confirmed = None
        self.frame_count = 0
