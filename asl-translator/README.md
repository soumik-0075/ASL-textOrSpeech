# 🤟 ASL → Speech Live Translator

> Real-time American Sign Language to Speech translation using MediaPipe, SVM + Random Forest ensemble, and HMM Viterbi smoothing. Supports letters (A-Z) and digits (0-9).

**MIT-WPU • SEM6 ML Lab Project**

---

## 📋 Prerequisites

Before you start, make sure you have these installed on your MacBook:

| Requirement | Check Command | Install |
|------------|---------------|---------|
| **Python 3.10+** | `python3 --version` | [python.org](https://www.python.org/downloads/) or `brew install python` |
| **pip** | `pip3 --version` | Comes with Python |
| **Webcam** | Built-in on MacBook ✅ | — |
| **Browser** | Chrome or Safari | — |
| **Java 17+** *(optional, for Spring Boot)* | `java --version` | `brew install openjdk@17` |
| **Maven** *(optional, for Spring Boot)* | `mvn --version` | `brew install maven` |

> **macOS Camera Permission**: The first time you run the data collector or gateway, macOS will ask for camera access. Click **Allow**.

---

## 🚀 Setup (One-Time)

Open **Terminal** and run these commands:

```bash
# 1. Navigate to the project folder
cd ~/Desktop/SEM6/ML/Lab/Project

# 2. Create a virtual environment (if not already done)
python3 -m venv venv

# 3. Activate the virtual environment
source venv/bin/activate

# 4. Install all dependencies
pip install -r asl-translator/python/requirements.txt
```

You should see `Successfully installed mediapipe opencv-python scikit-learn hmmlearn flask-socketio ...` at the end.

> **Tip**: Every time you open a new terminal window, you need to run `source venv/bin/activate` again before running any Python commands.

---

## ▶️ How to Run (3 Steps)

### Step 1: Collect or Import Training Data

You can either record your own data or import the external **ASL_HG_36000** dataset.

#### Option A: Import External Dataset (36,000 images)
The system is now integrated with the `ASL_HG_36000` dataset containing 36 classes (A-Z, 0-9).

> **Note**: This dataset does NOT include signs for **SPACE**, **DELETE**, or **NOTHING**. You should run the Data Collector (Option B) to add these manually for full functionality.

```bash
# Process the external images into 126-D landmark format
python augment_dataset.py
```

#### Option B: Record Custom Data
This opens your webcam and lets you record hand gestures for each ASL letter/digit.

**Controls (keyboard):**

| Key | Action |
|-----|--------|
| `A` to `Z` | Set the current letter label |
| `S` | Start / Stop recording |
| `Space` | Set label to SPACE |
| `Backspace` | Set label to DELETE |
| `N` | Set label to NOTHING |
| `Q` | Quit and save all data |

**How to collect data:**
1. Press a letter key (e.g., `A`)
2. Hold up the ASL sign for that letter in front of your webcam
3. Press `S` to start recording — hold the pose steady
4. The progress bar shows how many samples you've collected
5. Press `S` to stop, then switch to the next letter
6. Aim for **~200 samples per letter** for good accuracy
7. Press `Q` when done — data saves to `data/asl_landmarks.csv`

---

### Step 2: Train the Model

This trains the SVM + Random Forest ensemble and generates accuracy reports.

```bash
python trainer.py
```

**What happens:**
- Loads your collected data from `data/asl_landmarks.csv`
- Runs Stratified 5-Fold Cross-Validation
- Trains SVM (RBF kernel) + Random Forest (200 trees)
- Prints per-fold accuracy in the terminal
- Saves trained models to `models/` folder

**Output files:**

| File | What it is |
|------|-----------|
| `models/svm_model.pkl` | Trained SVM model |
| `models/rf_model.pkl` | Trained Random Forest model |
| `models/label_encoder.pkl` | Label encoder |
| `../reports/kfold_report.md` | K-Fold accuracy report (Markdown) |
| `../reports/confusion_matrix.png` | Confusion matrix heatmap image |
| `../reports/metrics.json` | Metrics data for Spring Boot dashboard |

---

### Step 3: Launch the Live Translator

This starts the real-time translation server with the web dashboard.

```bash
python flask_gateway.py
```

You'll see:
```
============================================================
  ASL-to-Speech Gateway
  WebSocket: ws://localhost:5001
  Dashboard: http://localhost:5001
============================================================
```

**Now open your browser:**

```
http://localhost:5001
```

1. Click **"Start Camera"** — your webcam feed appears
2. Show ASL hand signs — the system detects and displays the letter
3. Letters are composed into text in the text box
4. Click **🔊 Speak** to hear the composed text read aloud
5. Click **🗑️ Clear** to reset the text

**To stop:** Press `Ctrl+C` in the terminal.

---

## 🖥️ Spring Boot Dashboard (Optional)

The Spring Boot dashboard shows your model training metrics in a separate web UI.

```bash
# Make sure Java 17+ and Maven are installed
cd ~/Desktop/SEM6/ML/Lab/Project/asl-translator/spring-dashboard
mvn spring-boot:run
```

Open: **http://localhost:8080**

This shows K-Fold accuracy per fold, mean ensemble accuracy, training time, and architecture details. It reads from the `reports/metrics.json` file generated by `trainer.py`.

---

## 📁 Project Structure

```
asl-translator/
├── python/
│   ├── config.py              # All settings and constants
│   ├── normalizer.py          # Wrist-centric normalization math
│   ├── data_collector.py      # Step 1: Collect training data
│   ├── trainer.py             # Step 2: Train models
│   ├── hmm_smoother.py        # HMM temporal smoothing (Viterbi)
│   ├── inference_engine.py    # Real-time prediction engine
│   ├── flask_gateway.py       # Step 3: WebSocket server
│   ├── requirements.txt       # Python dependencies
│   ├── models/                # Trained .pkl files (after Step 2)
│   ├── data/                  # Training CSV (after Step 1)
│   └── static/                # Web dashboard
│       ├── index.html
│       ├── css/style.css
│       └── js/app.js
├── spring-dashboard/          # Spring Boot metrics dashboard
│   ├── pom.xml
│   └── src/main/...
├── reports/                   # Generated after Step 2
│   ├── kfold_report.md
│   ├── confusion_matrix.png
│   └── metrics.json
└── README.md                  # This file
```

---

## 🔧 Troubleshooting

### "Camera not working"
- **macOS**: Go to **System Settings → Privacy & Security → Camera** and make sure Terminal (or your IDE) has camera access
- Close any other app using the camera (FaceTime, Zoom, Photo Booth)

### "No module named 'mediapipe'"
```bash
# Make sure you activated the venv first
source ~/Desktop/SEM6/ML/Lab/Project/venv/bin/activate
pip install -r asl-translator/python/requirements.txt
```

### "Models not found" when running flask_gateway.py
- You need to run Step 1 (data_collector.py) and Step 2 (trainer.py) first
- The `.pkl` model files are generated by `trainer.py`

### "Address already in use" (port 5001)
```bash
# Kill whatever is using port 5001
lsof -ti:5001 | xargs kill -9
# Then re-run
python flask_gateway.py
```

### Low accuracy
- Collect more samples per letter (aim for 200+)
- Keep your hand well-lit and centered in the frame
- Hold each pose steady while recording
- Letters **J** and **Z** will have lower accuracy — they require motion, but we capture static poses only

### "lag" or slow response
- Make sure nothing else heavy is running on your MacBook
- The system uses `model_complexity=0` in MediaPipe (fastest mode)
- Close browser tabs you don't need

---

## 🧠 How It Works (Quick Summary)

```
Webcam → MediaPipe (21 hand points) → Normalize (subtract wrist, scale)
→ 63-feature vector → SVM + RF Ensemble → HMM Viterbi Smoothing
→ Debounce Buffer (mode of 10 frames) → Display letter → TTS speak
```

1. **MediaPipe** detects 21 hand landmarks (x, y, z each = 63 features)
2. **Wrist-Centric Normalization** makes it position/scale independent
3. **SVM + Random Forest** ensemble predicts the letter
4. **HMM Viterbi** smooths predictions over time (prevents flickering)
5. **Debounce Buffer** takes the most common of the last 10 predictions
6. **Web Speech API** speaks the composed text aloud

---

## 👤 Author

**Arnav Rampurkar** — MIT-WPU, SEM6 ML Lab Project, 2026
