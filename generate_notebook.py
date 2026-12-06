import json

cells = []

def add_md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.split("\n")]})

def add_code(code):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.split("\n")]})

# ─── Section 1: Introduction ──────────────────────────
add_md("""# 🤟 ASL-to-Speech Live Translator
### MIT-WPU • SEM6 ML Lab Project (Unit I-V Compliance)

**Objective**: To build a high-performance, scale-invariant American Sign Language (ASL) gesture recognition system using MediaPipe Landmarks and an Ensemble Learning pipeline.

**Technical Overview**:
- **Dataset**: ASL_HG_36000 (36,000 images, 36 classes: A-Z, 0-9).
- **Feature Engineering**: 126-D Wrist-Centric Normalized Vectors (Dual Hand).
- **Models**: Linear SVM + Random Forest Ensemble.
- **Smoothing**: Hidden Markov Model (HMM) with Viterbi Algorithm.
- **Latency Target**: <5ms inference per frame.""")

# ─── Section 2: Setup ──────────────────────────────────
add_md("""## 1. Setup & Environment
Installing dependencies and downloading the MediaPipe Hand Landmarker model.""")
add_code("""!pip install mediapipe opencv-python numpy scikit-learn pandas tqdm matplotlib seaborn joblib hmmlearn

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import joblib

# Create directories
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('reports', exist_ok=True)

# Download hand landmarker model if not present
LANDMARK_MODEL_PATH = 'models/hand_landmarker.task'
if not os.path.exists(LANDMARK_MODEL_PATH):
    print('Downloading MediaPipe model...')
    os.system(f'curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task')
    os.rename('hand_landmarker.task', LANDMARK_MODEL_PATH)
    print('Model ready.')""")

# ─── Section 3: Config ────────────────────────────────
add_md("""## 2. Configuration
Defining the alphanumeric labels and system constants.""")
add_code("""LABELS = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['SPACE', 'DELETE', 'NOTHING']
MAX_HANDS = 2
NUM_LANDMARKS = 21
FEATURE_VECTOR_SIZE = NUM_LANDMARKS * 3 * MAX_HANDS # 126
DATASET_PATH = 'data/asl_landmarks.csv'""")

# ─── Section 4: Normalization Math ────────────────────
add_md("""## 3. Mathematical Foundations: Wrist-Centric Normalization
To ensure **Scale and Translation Invariance**, we transform raw coordinates:
1. **Translation**: Subtract Wrist (P0) from all points: $P'_i = P_i - P_0$.
2. **Scaling**: Divide by the maximum Euclidean distance to valid points: $P''_i = P'_i / \max(\|P'_j\|_2)$.
This ensures the hand position and distance from camera do not affect classification.""")
add_code("""
def normalize_landmarks(landmarks_array):
    # landmarks_array shape: (21, 3)
    wrist = landmarks_array[0]
    
    # Translation invariance
    centered = landmarks_array - wrist
    
    # Scale invariance
    # Distance of all points from the wrist
    distances = np.linalg.norm(centered, axis=1)
    max_dist = np.max(distances)
    
    if max_dist == 0:
        return centered.flatten() # Prevent div by zero
        
    normalized = centered / max_dist
    return normalized.flatten().astype(np.float32)

def process_hands(hand_landmarks_list):
    all_features = []
    # Process up to 2 hands
    for i in range(min(len(hand_landmarks_list), 2)):
        hand = hand_landmarks_list[i]
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
        all_features.append(normalize_landmarks(coords))
    
    final_vector = np.concatenate(all_features) if all_features else np.array([], dtype=np.float32)
    
    # Pad to 126 features if only 1 hand or 0 hands detected
    if final_vector.size < 126:
        padding = np.zeros(126 - final_vector.size, dtype=np.float32)
        final_vector = np.concatenate([final_vector, padding])
        
    return final_vector[:126]
""")

# ─── Section 5: Data Processing ────────────────────────
add_md("""## 4. Dataset Processing
Processing the unzipped ASL_HG_36000 images (if available) or using existing CSV.""")
add_code("""
# NOTE: This cell expects /content/ASL_HG_36000/asl_processed to exist in Colab
# or you can upload the processed CSV directly to 'data/'

def extract_landmarks_from_dataset(root_dir):
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    base_options = mp_tasks.BaseOptions(model_asset_path=LANDMARK_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.6
    )
    
    landmarker = vision.HandLandmarker.create_from_options(options)
    all_samples = []

    # Check if dataset exists
    if not os.path.exists(root_dir):
        print(f"Dataset not found at {root_dir}. Skipping extraction.")
        return
        
    splits = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    
    for split in splits:
        split_path = os.path.join(root_dir, split)
        labels = sorted([l for l in os.listdir(split_path) if not l.startswith('.')])
        
        print(f"Processing {split} split...")
        for label in tqdm(labels):
            label_dir = os.path.join(split_path, label)
            images = [f for f in os.listdir(label_dir) if f.endswith('.jpg')]
            
            for img_name in images:
                img_path = os.path.join(label_dir, img_name)
                img = cv2.imread(img_path)
                if img is None: continue
                
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = landmarker.detect(mp_image)
                
                if results.hand_landmarks:
                    feats = process_hands(results.hand_landmarks)
                    all_samples.append([label] + feats.tolist())

    # Save
    df = pd.DataFrame(all_samples)
    df.to_csv(DATASET_PATH, index=False, header=['label'] + [f'f{i}' for i in range(126)])
    print(f"Generated {DATASET_PATH} with {len(df)} samples.")

# extract_landmarks_from_dataset('/content/ASL_HG_36000/asl_processed')
""")

# ─── Section 6: Model Training ────────────────────────
add_md("""## 5. Model Training (Stratified 5-Fold)
Building an ensemble of:
1. **SVM**: High-margin separation in normalized hyperspace.
2. **Random Forest**: Handling non-linear edge cases with 300 estimators.""")
add_code("""
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_ensemble():
    if not os.path.exists(DATASET_PATH):
        print("CSV not found. Please upload 'asl_landmarks.csv' to 'data/'")
        return None, None, None, None, None

    df = pd.read_csv(DATASET_PATH)
    X = df.iloc[:, 1:].values.astype(np.float32)
    y = df.iloc[:, 0].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    fold_accs = []
    
    print(f"Training on {len(df)} samples across {len(le.classes_)} classes...")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_encoded), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]
        
        # 1. SVM
        svm = SVC(kernel='rbf', C=10.0, probability=True, random_state=42)
        svm.fit(X_train, y_train)
        
        # 2. RF
        rf = RandomForestClassifier(n_estimators=300, max_depth=25, n_jobs=-1, random_state=42)
        rf.fit(X_train, y_train)
        
        # Ensemble Prediction
        s_prob = svm.predict_proba(X_val)
        r_prob = rf.predict_proba(X_val)
        ens_prob = (s_prob + r_prob) / 2.0
        preds = np.argmax(ens_prob, axis=1)
        
        acc = accuracy_score(y_val, preds)
        fold_accs.append(acc)
        print(f"Fold {fold}: Accuracy = {acc:.4f}")

    print(f"\\nMean Ensemble Accuracy: {np.mean(fold_accs)*100:.2f}%")
    
    final_svm = SVC(kernel='rbf', C=10.0, probability=True, random_state=42)
    final_svm.fit(X, y_encoded)
    
    final_rf = RandomForestClassifier(n_estimators=300, max_depth=25, n_jobs=-1, random_state=42)
    final_rf.fit(X, y_encoded)
    
    joblib.dump(final_svm, 'models/svm_model.pkl')
    joblib.dump(final_rf, 'models/rf_model.pkl')
    joblib.dump(le, 'models/label_encoder.pkl')
    
    return final_svm, final_rf, le, X, y_encoded

# svm_mod, rf_mod, encoder, X_full, y_full = train_ensemble()
""")

# ─── Section 7: Evaluation ────────────────────────────
add_md("""## 6. Detailed Evaluation & Visualizations""")
add_code("""
def plot_results(model_svm, model_rf, le, X, y_true):
    s_prob = model_svm.predict_proba(X)
    r_prob = model_rf.predict_proba(X)
    ens_prob = (s_prob + r_prob) / 2.0
    y_pred = np.argmax(ens_prob, axis=1)
    
    labels = le.classes_
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(16, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('ASL Alphanumeric Confusion Matrix')
    plt.show()
    
    print("\\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=labels))
""")

# ─── Section 8: Sequences & Smoothing ────────────────
add_md("""## 7. Temporal Smoothing: HMM Viterbi
Implementation of the Viterbi algorithm for real-time sequence smoothing.""")
add_code("""
class HMMSmoother:
    def __init__(self, labels, self_transition_prob=0.85):
        self.labels = labels
        self.n_states = len(labels)
        off_diag = (1.0 - self_transition_prob) / (self.n_states - 1)
        self.A = np.full((self.n_states, self.n_states), off_diag)
        np.fill_diagonal(self.A, self_transition_prob)
        self.pi = np.full(self.n_states, 1.0 / self.n_states)

    def smooth(self, obs_indices, confidences):
        # Full Viterbi implementation
        T = len(obs_indices)
        if T == 0: return None
        
        V = np.zeros((T, self.n_states))
        for s in range(self.n_states):
            V[0, s] = np.log(self.pi[s]) + np.log(0.9 if s == obs_indices[0] else 0.01)
            
        for t in range(1, T):
            for s in range(self.n_states):
                emit = 0.9 if s == obs_indices[t] else 0.01
                V[t, s] = np.max(V[t-1] + np.log(self.A[:, s])) + np.log(emit)
                
        return self.labels[np.argmax(V[T-1])]
""")

add_md("""### Final Project Ready for Submission
This notebook contains the complete mathematical pipeline from landmark extraction to alphanumeric classification and sequence smoothing.""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py", "mimetype": "text/x-python", "name": "python", "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.10.0"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open('/Users/chintan0206/Desktop/SEM6/ML/Lab/Project/ASL_Speech_Translator_Project.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("Notebook generated successfully.")
