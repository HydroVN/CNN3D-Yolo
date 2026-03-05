import os
import cv2
import torch
import time
import pickle
import numpy as np
from collections import deque
from ultralytics import YOLO
from torch import nn
from torchvision.models.video import r3d_18

from insightface.app import FaceAnalysis
from telegram_bot.telegram_alert import TelegramAlert

# ==========================
# CONFIG
# ==========================

VIDEO_PATH = r"D:\AI\Video_input\test1.mp4"

YOLO_MODEL = "yolo26m.pt"
CNN3D_MODEL = r"D:\AI\cnn3d_best.pt"
FACE_DB = r"D:\AI\face_embeddings.pkl"

LOG_DIR = r"D:\AI\logs"
IMG_DIR = os.path.join(LOG_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

BOT_TOKEN = "id-bot-token"  # Thay bằng token bot của bạn
CHAT_ID = "id-chat"      # Thay bằng chat ID của bạn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FACE_THRESHOLD = 0.45
NUM_FRAMES = 16
IMG_SIZE = 112
SKIP_FRAMES = 4 

# Thời gian (giây) cần thiết để một ID bị cảnh báo nếu vẫn ở trong vùng cấm và chưa nhận diện được khuôn mặt (UNKNOWN)
ALERT_DELAY = 10.0 

ACTION_CLASSES = {
    0: "Running",
    1: "Sitting",
    2: "Standing",
    3: "Walking",
}

# ==========================
# LOG FILE
# ==========================

LOG_FILE = os.path.join(LOG_DIR, "events.log")

def write_log(text):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")

# ==========================
# TELEGRAM
# ==========================

alert_bot = TelegramAlert(BOT_TOKEN, CHAT_ID, LOG_DIR)

# ==========================
# LOAD FACE DB
# ==========================

with open(FACE_DB, "rb") as f:
    face_db = pickle.load(f)

# ==========================
# INSIGHTFACE
# ==========================

face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
face_app.prepare(ctx_id=0, det_size=(640, 640))

# ==========================
# LOAD CNN3D
# ==========================

cnn3d = r3d_18(weights=None)
cnn3d.fc = nn.Linear(cnn3d.fc.in_features, len(ACTION_CLASSES))

state = torch.load(CNN3D_MODEL, map_location=DEVICE)
cnn3d.load_state_dict(state)
cnn3d.to(DEVICE).eval()

if DEVICE == "cuda":
    cnn3d.half()

# ==========================
# MEMORY
# ==========================

stable_id_map = {}
stable_counter = 0

stable_face_name = {}
stable_action = {}
zone_enter_time = {} # Lưu thời điểm (giây) ID bắt đầu vào vùng cấm

alerted_ids = set()
frame_buffers = {}

# ==========================
# ZONE
# ==========================

zone_pts = []
zone_ready = False

def draw_zone(event, x, y, flags, param):
    global zone_pts, zone_ready
    if event == cv2.EVENT_LBUTTONDOWN and not zone_ready:
        zone_pts.append((x, y))
    if event == cv2.EVENT_RBUTTONDOWN:
        zone_pts.clear()
        zone_ready = False

# ==========================
# LOAD YOLO
# ==========================

yolo = YOLO(YOLO_MODEL)

# ==========================
# MAIN
# ==========================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0: fps = 30
delay = int(1000 / fps)

cv2.namedWindow("SECURITY")
cv2.setMouseCallback("SECURITY", draw_zone)

write_log("===== START =====")
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret: break

    frame_count += 1

    results = yolo.track(
        frame,
        conf=0.4,
        classes=[0],
        persist=True,
        device=0,
        verbose=False
    )[0]

    if len(zone_pts) >= 2:
        pts = np.array(zone_pts, np.int32)
        cv2.polylines(frame, [pts], zone_ready, (0, 0, 255) if zone_ready else (0, 255, 255), 2)

    if results.boxes is not None and zone_ready:
        poly = np.array(zone_pts, np.int32)

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            yolo_id = int(box.id[0]) if box.id is not None else -1

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            inside = cv2.pointPolygonTest(poly, (cx, cy), False)

            if yolo_id not in stable_id_map:
                stable_counter += 1
                stable_id_map[yolo_id] = stable_counter

            sid = stable_id_map[yolo_id]
            frame_buffers.setdefault(sid, deque(maxlen=NUM_FRAMES))

            crop = frame[y1:y2, x1:x2]
            if crop.size:
                resized_crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
                frame_buffers[sid].append(cv2.cvtColor(resized_crop, cv2.COLOR_BGR2RGB))

            action = stable_action.get(sid, "...")
            if len(frame_buffers[sid]) == NUM_FRAMES:
                if frame_count % SKIP_FRAMES == 0 or action == "...":
                    clip = np.stack(frame_buffers[sid])
                    clip = torch.from_numpy(clip).permute(3,0,1,2).unsqueeze(0).float()/255.0
                    clip = clip.to(DEVICE)
                    if DEVICE == "cuda": clip = clip.half()

                    with torch.no_grad():
                        pred = cnn3d(clip).argmax(1).item()
                    action = ACTION_CLASSES[pred]
                    stable_action[sid] = action

            name = stable_face_name.get(sid, "UNKNOWN")
            if crop.size and name == "UNKNOWN":
                if frame_count % SKIP_FRAMES == 0:
                    faces = face_app.get(crop)
                    if faces:
                        emb = faces[0].embedding
                        best, best_name = 0, "UNKNOWN"
                        for person, db_emb in face_db.items():
                            sim = np.dot(emb, db_emb) / (np.linalg.norm(emb) * np.linalg.norm(db_emb))
                            if sim > best: best, best_name = sim, person
                        if best > FACE_THRESHOLD:
                            stable_face_name[sid] = best_name
                            name = best_name

            # ==========================
            # ALERT LOGIC (TIME DELAY)
            # ==========================
            if inside >= 0 and name == "UNKNOWN":
                # Lần đầu chạm vùng cấm thì bắt đầu bấm giờ
                if sid not in zone_enter_time:
                    zone_enter_time[sid] = time.time()
                
                # Cảnh báo nếu đã ở trong vùng liên tục >= ALERT_DELAY giây
                if time.time() - zone_enter_time[sid] >= ALERT_DELAY and sid not in alerted_ids:
                    msg = f"🚨 Người lạ xâm nhập | Hành động: {action}"
                    alert_bot.update_state(sid, True, frame, msg)
                    alerted_ids.add(sid)
                    write_log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | ID={sid} | UNKNOWN | {action} | IN_ZONE")
            else:
                # Reset bộ đếm nếu là người quen hoặc đi ra ngoài vùng cấm
                if sid in zone_enter_time:
                    del zone_enter_time[sid]

            # Xóa khỏi danh sách đã cảnh báo nếu ID ra khỏi vùng cấm
            if inside < 0 and sid in alerted_ids:
                alerted_ids.remove(sid)

            # ==========================
            # DRAW
            # ==========================
            label = f"{name} | {action} | SID {sid}"
            color = (0,0,255) if inside>=0 and name=="UNKNOWN" else (0,255,0)
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,label,(x1,y1-8), cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

    cv2.imshow("SECURITY", frame)
    key = cv2.waitKey(delay)
    if key in [27, ord("q")]: break
    if key == 13 and len(zone_pts) >= 3: zone_ready = True

write_log("===== END =====")
cap.release()
cv2.destroyAllWindows()