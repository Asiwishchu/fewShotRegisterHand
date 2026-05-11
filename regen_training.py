"""
regen_training.py
Regenerate asl_training.json using the best feature extractor:
  ANG + PWA  (922-dim, 95.03% leave-one-out accuracy)
"""

import os, cv2, math, json, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

DATASET       = r"C:\Users\33849\OneDrive\เดสก์ท็อป\cv_project\fewShotRegisterHand\asl_dataset\asl_dataset"
OUT           = r"C:\Users\33849\OneDrive\เดสก์ท็อป\cv_project\fewShotRegisterHand\asl_training.json"
MODEL         = r"C:\Users\33849\hand_landmarker.task"
MAX_PER_CLASS = 5
LETTERS       = set("abcdefghijklmnopqrstuvwxyz")

opts = mp_vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL),
    running_mode=mp_vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.2,
    min_hand_presence_confidence=0.2,
    min_tracking_confidence=0.2,
)
det = mp_vision.HandLandmarker.create_from_options(opts)

_TRIPLETS = [
    (0,1,2),(1,2,3),(2,3,4),
    (0,5,6),(5,6,7),(6,7,8),
    (0,9,10),(9,10,11),(10,11,12),
    (0,13,14),(13,14,15),(14,15,16),
    (0,17,18),(17,18,19),(18,19,20),
    (1,0,5),(5,0,9),(9,0,13),(13,0,17),(1,0,17),
]

def read_img(path):
    with open(path, "rb") as f:
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def get_features(lm):
    """922-dim ANG (40) + PWA (882)."""
    # ANG
    ang = []
    for a, j, c in _TRIPLETS:
        u = np.array([lm[a].x-lm[j].x, lm[a].y-lm[j].y, lm[a].z-lm[j].z])
        v = np.array([lm[c].x-lm[j].x, lm[c].y-lm[j].y, lm[c].z-lm[j].z])
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        theta = 0.0 if nu < 1e-8 or nv < 1e-8 else math.acos(float(np.clip(np.dot(u,v)/(nu*nv), -1.0, 1.0)))
        ang += [math.sin(theta), math.cos(theta)]
    # PWA
    pwa = []
    for i in range(21):
        for j in range(21):
            dx = lm[j].x - lm[i].x
            dy = lm[j].y - lm[i].y
            if abs(dx) < 1e-9 and abs(dy) < 1e-9:
                pwa += [0.0, 1.0]
            else:
                a = math.atan2(dy, dx)
                pwa += [math.sin(a), math.cos(a)]
    return ang + pwa

samples = []
for cls in sorted(os.listdir(DATASET)):
    if cls not in LETTERS:
        continue
    cls_dir = os.path.join(DATASET, cls)
    if not os.path.isdir(cls_dir):
        continue
    imgs = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg",".jpeg",".png")))[:MAX_PER_CLASS]
    found = 0
    for img_f in imgs:
        frame = read_img(os.path.join(cls_dir, img_f))
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if r.hand_landmarks:
            samples.append({"class": cls, "features": get_features(r.hand_landmarks[0])})
            found += 1
    print(f"{cls}: {found}/{len(imgs)}")

with open(OUT, "w") as f:
    json.dump({"samples": samples}, f)
print(f"Done: {len(samples)} samples (922-dim ANG+PWA) -> asl_training.json")
