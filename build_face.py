import os
import cv2
import numpy as np
import pickle
from insightface.app import FaceAnalysis

DB_DIR = r"D:\AI\datasets\Face"

OUT_FILE = "face_embeddings.pkl"

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

db = {}

for person in os.listdir(DB_DIR):

    person_dir = os.path.join(DB_DIR, person)
    if not os.path.isdir(person_dir):
        continue

    embeds = []

    for img_name in os.listdir(person_dir):

        img_path = os.path.join(person_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        faces = app.get(img)

        if len(faces) == 0:
            continue

        embeds.append(faces[0].embedding)

    if len(embeds) > 0:
        db[person] = np.mean(embeds, axis=0)

print("Saved persons:", list(db.keys()))

with open(OUT_FILE, "wb") as f:
    pickle.dump(db, f)

print("✅ Saved to", OUT_FILE)
