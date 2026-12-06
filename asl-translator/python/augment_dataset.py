"""
ASL Dataset Augmenter
=====================
Processes the external ASL_HG_36000 dataset, extracts landmarks,
normalizes them, and appends them to our master dataset.

This script converts raw images to the 63-feature landmark format
required by our SVM/RF ensemble.
"""
import csv
import os
import sys
import glob

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from config import (
    DATASET_PATH,
    HAND_LANDMARKER_MODEL,
    LABELS,
    MEDIAPIPE_CONFIG,
    FEATURE_VECTOR_SIZE,
)
from normalizer import normalize_landmarks

# ─── MediaPipe Tasks API imports ─────────────────────────
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

EXTERNAL_DATASET_ROOT = "/Users/chintan0206/Desktop/SEM6/ML/Lab/Project/ASL-HG American Sign Language Hand Gesture Image D/ASL_HG_36000/asl_processed"

class DatasetAugmenter:
    def __init__(self):
        if not os.path.exists(HAND_LANDMARKER_MODEL):
            print(f"[ERROR] Landmarker model not found.")
            sys.exit(1)

        # Initialize MediaPipe (IMAGE mode for static files)
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_MODEL),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=2, # Support two-handed signs
            min_hand_detection_confidence=0.6,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

    def process_image(self, image_path):
        """Extracts 126-feature vector from a single image."""
        img = cv2.imread(image_path)
        if img is None:
            return None

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        results = self.landmarker.detect(mp_image)

        if results.hand_landmarks:
            from normalizer import process_hands
            return process_hands(results.hand_landmarks)
        return None

    def run(self):
        print(f"Starting dataset augmentation from: {EXTERNAL_DATASET_ROOT}")
        
        # Check if root exists
        if not os.path.exists(EXTERNAL_DATASET_ROOT):
            print(f"[ERROR] Could not find dataset at {EXTERNAL_DATASET_ROOT}")
            return

        all_samples = []
        
        # Walk through train and test folders
        for split in ["train", "test"]:
            split_path = os.path.join(EXTERNAL_DATASET_ROOT, split)
            if not os.path.exists(split_path):
                continue
                
            labels_available = os.listdir(split_path)
            print(f"\nProcessing {split} split...")
            
            for label in tqdm(labels_available):
                if label.startswith("."): continue
                
                label_dir = os.path.join(split_path, label)
                if not os.path.isdir(label_dir): continue
                
                # The dataset uses '0'-'9', 'A'-'Z'
                # Our config LABELS also uses '0'-'9', 'A'-'Z'
                
                image_files = glob.glob(os.path.join(label_dir, "*.jpg"))
                
                for img_file in image_files:
                    features = self.process_image(img_file)
                    if features is not None:
                        all_samples.append([label] + features.tolist())

        # Save to CSV
        if not all_samples:
            print("No landmarks detected in any images.")
            return

        file_exists = os.path.exists(DATASET_PATH)
        with open(DATASET_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                header = ["label"] + [f"f{i}" for i in range(FEATURE_VECTOR_SIZE)]
                writer.writerow(header)
            writer.writerows(all_samples)

        print(f"\n[DONE] Added {len(all_samples)} samples to {DATASET_PATH}")
        print(f"Labels processed: {sorted(list(set(s[0] for s in all_samples)))}")

if __name__ == "__main__":
    augmenter = DatasetAugmenter()
    augmenter.run()
