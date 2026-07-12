import cv2
import json
import os
import time
import asyncio
import threading
from typing import Dict, List, Optional
from fastapi import FastAPI, Request, Response, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="AuraFace - Face Recognition Portal")

# Recognition log list
recognition_events = []

# Thread-safe Camera State Manager
class CameraManager:
    def __init__(self):
        self.cap = None
        self.active_mode = None  # None, "detect", "capture"
        self.capture_id = None
        self.capture_count = 0
        self.capture_max = 30
        self.confidence_threshold = 60.0
        
        self.frame_bytes = None  # Cache for JPEG encoded bytes
        self.is_running = False
        self.thread = None
        self.lock = threading.Lock()

camera_mgr = CameraManager()

def log_recognition_event(user_id: int, name: str, accuracy: float, status: str):
    current_time = time.time()
    # Avoid duplicate events within a 5-second window
    last_event = next((e for e in reversed(recognition_events) if e["user_id"] == user_id), None)
    
    if last_event is None or (current_time - last_event["timestamp"] > 5):
        recognition_events.append({
            "user_id": user_id,
            "name": name,
            "accuracy": f"{accuracy:.1f}%",
            "status": status,
            "timestamp": current_time,
            "time_str": time.strftime("%H:%M:%S")
        })
        if len(recognition_events) > 50:
            recognition_events.pop(0)

def count_user_images(user_id: str) -> int:
    if not os.path.exists("dataset"):
        return 0
    prefix = f"User.{user_id}."
    count = 0
    for f in os.listdir("dataset"):
        if f.startswith(prefix) and f.endswith(".jpg"):
            count += 1
    return count

def camera_thread_worker():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    
    recognizer = None
    last_mode = None
    names = {}
    font = cv2.FONT_HERSHEY_SIMPLEX
    consecutive_failures = 0

    while camera_mgr.is_running:
        if camera_mgr.active_mode is None:
            # Idle mode: Release camera if we have it open
            if camera_mgr.cap is not None:
                print("[INFO] Releasing camera.", flush=True)
                camera_mgr.cap.release()
                camera_mgr.cap = None
            time.sleep(0.1)
            continue

        # Open camera if not already open
        if camera_mgr.cap is None:
            print("[INFO] Opening camera index 0...", flush=True)
            camera_mgr.cap = cv2.VideoCapture(0)

            if not camera_mgr.cap.isOpened():
                print("[ERROR] Camera could not be opened.", flush=True)
                camera_mgr.cap = None
                camera_mgr.active_mode = None
                time.sleep(0.5)
                continue

            camera_mgr.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera_mgr.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            time.sleep(0.5)  # Let camera warm up
            consecutive_failures = 0

        # Mode transition: reload model or users list
        if camera_mgr.active_mode != last_mode:
            last_mode = camera_mgr.active_mode
            if last_mode == "detect":
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                if os.path.exists("trainer.yml"):
                    try:
                        recognizer.read("trainer.yml")
                        print("[INFO] LBPH Recognizer model loaded successfully.", flush=True)
                    except Exception as e:
                        print(f"[ERROR] Error loading trainer.yml: {e}", flush=True)
                        recognizer = None
                else:
                    recognizer = None
                
                # Load names mapping
                names = {}
                if os.path.exists("users.json"):
                    try:
                        with open("users.json", "r") as f:
                            raw_names = json.load(f)
                            names = {int(k): v for k, v in raw_names.items()}
                    except Exception:
                        pass

        ret, raw_frame = camera_mgr.cap.read()
        if not ret:
            consecutive_failures += 1
            if consecutive_failures % 30 == 0:  # Log warning once per second
                print(f"[WARNING] Failed to read frame from camera. Failure count: {consecutive_failures}", flush=True)
            time.sleep(0.033)
            continue

        consecutive_failures = 0
        
        # Optimize: Force resize high-resolution cameras down to 640x480 immediately
        h, w = raw_frame.shape[:2]
        if w > 640 or h > 480:
            frame_to_process = cv2.resize(raw_frame, (640, 480))
        else:
            frame_to_process = raw_frame.copy()

        gray = cv2.cvtColor(frame_to_process, cv2.COLOR_BGR2GRAY)

        if camera_mgr.active_mode == "capture" and camera_mgr.capture_id is not None:
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                camera_mgr.capture_count += 1
                os.makedirs("dataset", exist_ok=True)
                cv2.imwrite(
                    f"dataset/User.{camera_mgr.capture_id}.{camera_mgr.capture_count}.jpg",
                    gray[y:y+h, x:x+w]
                )
                cv2.rectangle(frame_to_process, (x, y), (x+w, y+h), (0, 165, 255), 2)
                break  # Record one face frame at a time

            cv2.putText(
                frame_to_process,
                f"Capturing: {camera_mgr.capture_count} / {camera_mgr.capture_max}",
                (20, 40),
                font,
                0.8,
                (0, 165, 255),
                2
            )

            if camera_mgr.capture_count >= camera_mgr.capture_max:
                print(f"[INFO] Dataset capture completed for user ID {camera_mgr.capture_id}", flush=True)
                camera_mgr.active_mode = None

        elif camera_mgr.active_mode == "detect":
            # scaleFactor=1.3 is faster than 1.2
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80)
            )

            for (x, y, w, h) in faces:
                if recognizer is not None:
                    id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                    accuracy = max(0.0, min(100.0, 100.0 - confidence))

                    if confidence < camera_mgr.confidence_threshold:
                        name = names.get(id, f"User {id}")
                        color = (46, 204, 113)  # Emerald green (BGR)
                        status = "Recognized"
                    else:
                        name = "Unknown"
                        color = (231, 76, 60)  # Red (BGR)
                        status = "Unknown"
                    
                    cv2.rectangle(frame_to_process, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame_to_process, name, (x, y - 25), font, 0.7, color, 2)
                    cv2.putText(frame_to_process, status, (x, y - 5), font, 0.5, color, 1)
                    cv2.putText(frame_to_process, f"Conf: {accuracy:.1f}%", (x, y + h + 20), font, 0.6, color, 2)

                    log_recognition_event(id, name, accuracy, status)
                else:
                    cv2.rectangle(frame_to_process, (x, y), (x+w, y+h), (255, 255, 255), 2)
                    cv2.putText(frame_to_process, "Model Not Trained", (x, y - 10), font, 0.6, (255, 255, 255), 2)

        # Optimize: Encode to JPEG once inside the background thread
        ret, jpeg = cv2.imencode('.jpg', frame_to_process, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ret:
            with camera_mgr.lock:
                camera_mgr.frame_bytes = jpeg.tobytes()
        
        time.sleep(0.033)  # Loop around ~30 FPS

    # Final cleanup if loop finishes
    if camera_mgr.cap is not None:
        camera_mgr.cap.release()
        camera_mgr.cap = None

@app.on_event("startup")
def startup_event():
    camera_mgr.is_running = True
    camera_mgr.thread = threading.Thread(target=camera_thread_worker, daemon=True)
    camera_mgr.thread.start()
    print("[INFO] Camera background thread started.", flush=True)

@app.on_event("shutdown")
def shutdown_event():
    camera_mgr.is_running = False
    if camera_mgr.thread is not None:
        camera_mgr.thread.join(timeout=2.0)
    print("[INFO] Camera background thread stopped.", flush=True)

@app.get("/")
def read_root():
    template_path = os.path.join("templates", "index.html")
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h3>templates/index.html not found!</h3>")

@app.get("/api/users")
def get_users():
    names = {}
    if os.path.exists("users.json"):
        try:
            with open("users.json", "r") as f:
                names = json.load(f)
        except Exception:
            pass
    
    user_list = []
    for uid, name in names.items():
        user_list.append({
            "id": uid,
            "name": name,
            "image_count": count_user_images(uid)
        })
    user_list.sort(key=lambda x: int(x["id"]) if x["id"].isdigit() else 999)
    return user_list

class UserModel(BaseModel):
    id: str
    name: str

@app.post("/api/users")
def save_user(user: UserModel):
    names = {}
    if os.path.exists("users.json"):
        try:
            with open("users.json", "r") as f:
                names = json.load(f)
        except Exception:
            pass
            
    names[user.id] = user.name
    with open("users.json", "w") as f:
        json.dump(names, f, indent=2)
    return {"status": "success", "user": user}

@app.delete("/api/users/{user_id}")
def delete_user(user_id: str):
    names = {}
    if os.path.exists("users.json"):
        try:
            with open("users.json", "r") as f:
                names = json.load(f)
        except Exception:
            pass
    
    if user_id in names:
        del names[user_id]
        with open("users.json", "w") as f:
            json.dump(names, f, indent=2)
            
    # Delete images
    if os.path.exists("dataset"):
        prefix = f"User.{user_id}."
        for f in os.listdir("dataset"):
            if f.startswith(prefix) and f.endswith(".jpg"):
                try:
                    os.remove(os.path.join("dataset", f))
                except Exception:
                    pass
    return {"status": "success", "message": f"User {user_id} deleted"}

async def stream_frames_generator(request: Request):
    last_frame_bytes = None
    try:
        while camera_mgr.active_mode is not None:
            if await request.is_disconnected():
                print("[INFO] Client disconnected.", flush=True)
                break
                
            frame_bytes = None
            with camera_mgr.lock:
                frame_bytes = camera_mgr.frame_bytes

            if frame_bytes is not None and frame_bytes != last_frame_bytes:
                last_frame_bytes = frame_bytes
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            # Short sleep to prevent CPU spinning while checking for new frames
            await asyncio.sleep(0.01)
    finally:
        print("[INFO] Stream generator connection closed.", flush=True)
        camera_mgr.active_mode = None

@app.get("/api/stream/detect")
async def stream_detect(request: Request):
    camera_mgr.active_mode = "detect"
    return StreamingResponse(stream_frames_generator(request), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/stream/capture/{user_id}")
async def stream_capture(user_id: int, request: Request):
    camera_mgr.capture_id = user_id
    camera_mgr.capture_count = 0
    camera_mgr.active_mode = "capture"
    return StreamingResponse(stream_frames_generator(request), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/stream/stop")
async def stop_stream():
    camera_mgr.active_mode = None
    # Wait briefly for thread to set cap to None
    for _ in range(10):
        if camera_mgr.cap is None:
            break
        await asyncio.sleep(0.1)
    return {"status": "stopped"}

@app.get("/api/events")
def get_events():
    return recognition_events

@app.get("/api/events/clear")
def clear_events():
    recognition_events.clear()
    return {"status": "cleared"}

@app.post("/api/settings/threshold")
def set_threshold(threshold: float):
    camera_mgr.confidence_threshold = threshold
    return {"status": "success", "threshold": threshold}

@app.get("/api/settings")
def get_settings():
    return {
        "confidence_threshold": camera_mgr.confidence_threshold,
        "camera_active": camera_mgr.cap is not None,
        "active_mode": camera_mgr.active_mode
    }

def run_training_logic():
    import numpy as np
    from PIL import Image
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    path = "dataset"
    
    if not os.path.exists(path) or not os.listdir(path):
        return {"status": "error", "message": "No training images found in dataset folder."}
        
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []
    
    for image_path in image_paths:
        filename = os.path.basename(image_path)
        if not filename.startswith("User."):
            continue
        parts = filename.split(".")
        if len(parts) < 3:
            continue
        try:
            id = int(parts[1])
            gray_img = Image.open(image_path).convert('L')
            img_numpy = np.array(gray_img, 'uint8')
            face_samples.append(img_numpy)
            ids.append(id)
        except Exception:
            continue
            
    if not face_samples:
        return {"status": "error", "message": "No valid training samples found."}
        
    recognizer.train(face_samples, np.array(ids))
    recognizer.write("trainer.yml")
    return {"status": "success", "samples": len(face_samples), "users": len(set(ids))}

@app.post("/api/train")
async def train_model():
    camera_mgr.active_mode = None
    # Wait for the background thread to release the camera
    for _ in range(20):
        if camera_mgr.cap is None:
            break
        await asyncio.sleep(0.1)

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, run_training_logic)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
