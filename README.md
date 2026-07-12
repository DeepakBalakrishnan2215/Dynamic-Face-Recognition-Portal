# AuraFace — Dynamic Face Recognition Portal (v2.0)

AuraFace is a premium, real-time face recognition and profile database management system built using **FastAPI** and **OpenCV (LBPH Recognizer & Haar Cascade Classifiers)**. It features a stunning, responsive dark-mode/glassmorphic web dashboard alongside fully upgraded command-line tools.

---

## ✨ Features
1. **Dynamic Web Dashboard**:
   - **Real-Time Stream**: Stream the local webcam directly inside the web browser overlayed with tracking HUD boundaries, prediction tags, and confidence scores.
   - **Activity Timeline**: A live log capturing recognized/unknown faces, calculated match accuracy, and local timestamps.
   - **User Registry**: Card layout showing all profiles, individual image dataset count metrics, and deletion commands.
   - **Web-based dataset capture**: Register a profile name and trigger webcam capturing directly in the browser (saves 30 grayscale images).
   - **Visual Model Trainer**: Single-click button to compile the LBPH recognizer models with console print feedback.
   - **Confidence Sensitivity Slider**: Set the LBPH verification confidence threshold dynamically.
2. **Registry Sync (`users.json`)**:
   - Replaced hardcoded scripts with a dynamic registry file. Both the dashboard server and traditional CLI scripts sync user names dynamically.
3. **Core Script Upgrades**:
   - Modernized local CLI scripts for standalone execution: `detect.py`, `dataset_capture.py`, and `Train.py`.

---

## ⚡ Performance Optimizations (Version 2.0)
We designed the Version 2.0 update to run extremely fast on local systems:
- **Thread-safe Frame Reader**: Grabs camera feeds in a dedicated background daemon thread to eliminate asyncio event-loop blocks.
- **Single-pass JPEG Compression**: Performs CPU-heavy JPEG encoding (`cv2.imencode`) exactly once per frame inside the worker thread instead of on every request.
- **Byte Stream Caching**: Compares new frames with the cached buffer to prevent streaming duplicate frames, saving rendering and networking resources in the browser.
- **Auto-Downscaling**: Grabs camera feeds and downscales high resolutions down to standard 640x480 for fast Haar Cascade execution.

---

## 🛠️ Requirements & Setup

### 1. Install Dependencies
Make sure you have Python 3.10+ installed. Install the required libraries:
```bash
pip install fastapi uvicorn opencv-python opencv-contrib-python numpy pillow
```

### 2. File Architecture
```
Project-2/
├── app.py                # FastAPI Server
├── detect.py             # CLI Live Recognition
├── dataset_capture.py    # CLI Dataset Capturing
├── Train.py              # CLI Model Trainer
├── users.json            # Dynamic Name Registry database
├── trainer.yml           # Trained LBPH Model parameters
├── templates/
│   └── index.html        # AuraFace Web Interface Frontend
└── dataset/              # Folder containing face crop JPEGs
```

---

## 🚀 How to Run AuraFace

### Option A: Open the Web Portal (Recommended)
1. Start the FastAPI local server:
   ```bash
   uvicorn app:app --port 8000 --reload
   ```
2. Navigate to your web browser and open:
   [http://localhost:8000](http://localhost:8000)

### Option B: Run Standalone CLI Scripts
- **Record Faces**: `python dataset_capture.py` (Enter name and ID to save to `users.json`).
- **Train Classifier**: `python Train.py` (Updates `trainer.yml` parameters).
- **Run Recognition**: `python detect.py` (Opens native window mapping names dynamically from `users.json`).

---

## 💡 Troubleshooting
* **Camera not turning on**: Make sure no other application (Zoom, MS Teams, Skype, OBS, or another Python script) is currently locking your camera. Windows only permits a single process to access webcam hardware at a time.
* **Model Not Trained**: If you see a white border saying "Model Not Trained" during detection, add a profile, capture 30 images, navigate to the **Model Training** tab, and click **Begin Training Process**.
