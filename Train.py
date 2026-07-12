import cv2
import numpy as np
from PIL import Image
import os

# Create LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Path to dataset folder
path = "dataset"

def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []

    for image_path in image_paths:
        filename = os.path.basename(image_path)

        # Process only images with format: User.<id>.<count>.jpg
        if not filename.startswith("User."):
            continue

        parts = filename.split(".")
        if len(parts) < 3:
            continue

        try:
            id = int(parts[1])
        except ValueError:
            continue

        # Convert image to grayscale
        gray_img = Image.open(image_path).convert('L')
        img_numpy = np.array(gray_img, 'uint8')

        face_samples.append(img_numpy)
        ids.append(id)

    return face_samples, ids


# Get faces and IDs
faces, ids = get_images_and_labels(path)

# Train model
recognizer.train(faces, np.array(ids))

# Save trained model
recognizer.write("trainer.yml")

print("✅ trainer.yml created successfully")