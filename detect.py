import cv2
import json
import os

# -------------------------------
# Load Face Recognizer
# -------------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# -------------------------------
# Load Haar Cascade
# -------------------------------
faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

font = cv2.FONT_HERSHEY_SIMPLEX

# -------------------------------
# Dynamic User Names
# -------------------------------
names = {}
if os.path.exists("users.json"):
    try:
        with open("users.json", "r") as f:
            raw_names = json.load(f)
            names = {int(k): v for k, v in raw_names.items()}
    except Exception as e:
        print(f"Warning: Could not parse users.json: {e}")
if not names:
    names = {
        1: "Deepak",
        2: "User2",
        3: "Dia",
        4: "User4",
        5: "User5"
    }

# -------------------------------
# Start Camera
# -------------------------------
cam = cv2.VideoCapture(0)

cam.set(3, 640)
cam.set(4, 480)

print("Face Recognition Started...")
print("Press ESC to Exit")

while True:

    ret, img = cam.read()

    if not ret:
        print("Failed to access camera.")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:

        # Predict face
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        # Lower confidence = better match
        if confidence < 70:

            name = names.get(id, f"User {id}")

            accuracy = 100 - confidence

            color = (0, 255, 0)      # Green

            status = "Recognized"

        else:

            name = "Unknown"

            accuracy = 100 - confidence

            color = (0, 0, 255)      # Red

            status = "Unknown"

        # Draw Face Rectangle
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 3)

        # Name
        cv2.putText(
            img,
            name,
            (x, y-30),
            font,
            0.8,
            color,
            2
        )

        # Status
        cv2.putText(
            img,
            status,
            (x, y-5),
            font,
            0.6,
            color,
            2
        )

        # Accuracy
        cv2.putText(
            img,
            f"{accuracy:.1f}%",
            (x, y+h+25),
            font,
            0.7,
            color,
            2
        )

    cv2.imshow("Face Recognition", img)

    key = cv2.waitKey(1)

    # ESC key
    if key == 27:
        break

cam.release()
cv2.destroyAllWindows()