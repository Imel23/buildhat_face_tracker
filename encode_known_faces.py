import face_recognition
import os
import numpy as np

known_face_encodings = []
known_face_names = []

# Loop through all known face images
for filename in os.listdir("known_faces"):
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue  # skip non-image files
    image = face_recognition.load_image_file(f"known_faces/{filename}")
    encodings = face_recognition.face_encodings(image)
    if len(encodings) == 0:
        print(f"⚠️ No face found in {filename}, skipping...")
        continue
    known_face_encodings.append(encodings[0])
    known_face_names.append(os.path.splitext(filename)[0])

# Save to a compressed NumPy file
np.savez("encodings_database.npz", encodings=known_face_encodings, names=known_face_names)
print("✅ Encodings saved to encodings_database.npz")

