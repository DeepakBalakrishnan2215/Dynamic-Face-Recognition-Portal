import cv2
import os
import json

# Load existing user registry
names = {}
if os.path.exists("users.json"):
    try:
        with open("users.json", "r") as f:
            names = json.load(f)
    except Exception as e:
        print(f"Warning: Could not parse users.json: {e}")

face_id_str = input("Enter User ID (or press Enter to auto-generate): ").strip()
if face_id_str == "":
    # Auto-generate next ID
    existing_ids = [int(k) for k in names.keys()]
    face_id = max(existing_ids) + 1 if existing_ids else 1
    print(f"Auto-generated User ID: {face_id}")
else:
    face_id = int(face_id_str)

# Ask for user name
default_name = names.get(str(face_id), f"User{face_id}")
user_name = input(f"Enter Name for User {face_id} [Default: {default_name}]: ").strip()
if not user_name:
    user_name = default_name

# Save back to users.json
names[str(face_id)] = user_name
try:
    with open("users.json", "w") as f:
        json.dump(names, f, indent=2)
except Exception as e:
    print(f"Warning: Could not write to users.json: {e}")

cam = cv2.VideoCapture(0)
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

count = 0

os.makedirs("dataset", exist_ok=True)

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        count += 1
        cv2.imwrite(
            f"dataset/User.{face_id}.{count}.jpg",
            gray[y:y+h, x:x+w]
        )
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)

    cv2.imshow('Capturing Faces', img)

    if cv2.waitKey(1) == 27 or count >= 30:
        break

cam.release()
cv2.destroyAllWindows()