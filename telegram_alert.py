import requests
import time
import threading
import cv2
import os


class TelegramAlert:

    def __init__(self, token, chat_id, log_dir):

        self.token = token
        self.chat_id = chat_id
        self.api_url = f"https://api.telegram.org/bot{token}"

        self.img_dir = os.path.join(log_dir, "images")
        os.makedirs(self.img_dir, exist_ok=True)

        # ===== STATE =====
        self.inside_state = {}          # track_id -> bool
        self.last_sent_time = {}        # track_id -> timestamp

        # ===== CONFIG =====
        self.ID_COOLDOWN = 60           # mỗi ID chờ 60s mới gửi lại
        self.GLOBAL_COOLDOWN = 1.5      # hệ thống chờ 1.5s giữa 2 lần gửi
        self.global_last_sent = 0

        self.lock = threading.Lock()

    # ==========================================
    # SEND TELEGRAM (ASYNC THREAD)
    # ==========================================

    def _send_async(self, frame, caption, track_id):

        def task():
            try:
                ts = time.strftime("%Y%m%d_%H%M%S")
                filename = f"{ts}_id{track_id}.jpg"
                img_path = os.path.join(self.img_dir, filename)

                cv2.imwrite(img_path, frame)

                url = f"{self.api_url}/sendPhoto"

                with open(img_path, "rb") as f:
                    files = {"photo": f}
                    data = {
                        "chat_id": self.chat_id,
                        "caption": caption,
                        "parse_mode": "HTML",
                    }

                    r = requests.post(url, files=files, data=data, timeout=10)

                print("Telegram status:", r.status_code)
                if r.status_code != 200:
                    print("Telegram error:", r.text)

            except Exception as e:
                print("❌ Telegram Exception:", e)

        threading.Thread(target=task, daemon=True).start()

    # ==========================================
    # UPDATE STATE + ALERT LOGIC
    # ==========================================

    def update_state(self, track_id, inside, frame, msg):

        now = time.time()
        send_alert = False

        with self.lock:

            prev_inside = self.inside_state.get(track_id, False)

            # ===============================
            # CASE 1: Người vừa vào vùng
            # ===============================
            if not prev_inside and inside:

                id_ok = (now - self.last_sent_time.get(track_id, 0)) > self.ID_COOLDOWN
                global_ok = (now - self.global_last_sent) > self.GLOBAL_COOLDOWN

                if id_ok and global_ok:
                    send_alert = True
                    self.last_sent_time[track_id] = now
                    self.global_last_sent = now

            # Update state
            self.inside_state[track_id] = inside

            # ===============================
            # CASE 2: Người ra khỏi vùng
            # ===============================
            if not inside:
                # reset để lần sau vào lại sẽ gửi tiếp
                self.inside_state[track_id] = False

        # ==========================================
        # SEND ALERT
        # ==========================================

        if send_alert:

            caption = (
                "🚨 <b>CẢNH BÁO AN NINH</b>\n"
                "━━━━━━━━━━━━━━━━━━\n"
                f"👤 ID: {track_id}\n"
                f"{msg}\n"
                f"🕒 Thời gian: {time.strftime('%H:%M:%S')}"
            )

            self._send_async(frame.copy(), caption, track_id)