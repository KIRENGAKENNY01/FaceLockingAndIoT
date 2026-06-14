import cv2
import numpy as np
import time
import json
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import paho.mqtt.client as mqtt
import threading  # <-- for terminal input

try:
    import mediapipe as mp
except ImportError:
    mp = None

import csv
from datetime import datetime

from .recognize import FaceDBMatcher, ArcFaceEmbedderONNX, HaarFaceMesh5pt, load_db_npz, align_face_5pt


@dataclass
class ActionRecord:
    timestamp: float
    action_type: str
    description: str


class FaceLockingMQTT:
    def __init__(self, db_path: Path, team_id: str, broker: str,
                 model_path: str = "models/arcface.onnx"):

        self.db_path = db_path
        self.team_id = team_id
        self.broker = broker

        self.matcher = FaceDBMatcher(load_db_npz(db_path), dist_thresh=0.35)
        self.embedder = ArcFaceEmbedderONNX(model_path=model_path)
        self.detector = HaarFaceMesh5pt()

        # Locking state
        self.selected_name: Optional[str] = None
        self.is_locked = False
        self.last_seen_time = 0
        self.lock_timeout = 3.0

        # Tracking Stability
        self.smooth_box: Optional[np.ndarray] = None
        self.prev_centroid: Optional[np.ndarray] = None
        self.ema_alpha = 0.5

        # MQTT
        self.mqtt_client = mqtt.Client()
        self.topic_movement = f"vision/{team_id}/movement"
        self.topic_heartbeat = f"vision/{team_id}/heartbeat"
        self.last_heartbeat = 0
        self.current_state = "NO_FACE"
        self.last_publish_time = 0

        # SEARCH MODE
        self.searching = False
        self.search_start_time = 0
        self.search_duration = 3.0  # seconds for 180° rotation
        self.no_face_start_time = 0
        self.no_face_timeout = 1.0  # start search after 1 second of no face

        self.history: list[ActionRecord] = []
        self.history_file: Optional[Path] = None

        # Logging
        self.log_file = Path("data/system_log.csv")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_file.exists():
            with open(self.log_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "datetime", "speaker_id", "confidence", "motor_command"])

        # Landmarks indices
        self.L_EYE = [33, 160, 158, 133, 153, 144]
        self.R_EYE = [362, 385, 387, 263, 373, 380]
        self.MOUTH = [61, 291, 0, 17]

        # Thread-safe lock for terminal input
        self.lock_input = threading.Lock()

    # ---------------- HISTORY LOGGING ---------------- #

    def start_history_logging(self):
        if not self.selected_name: return
        ts = time.strftime("%Y%m%d%H%M%S")
        filename = f"{self.selected_name.lower()}_history_{ts}.txt"
        self.history_file = Path("data/history") / filename
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        self.record_action("LOCK_START", f"System locked onto {self.selected_name}")

    def record_action(self, action_type: str, description: str):
        now = time.time()
        record = ActionRecord(now, action_type, description)
        self.history.append(record)
        
        if self.history_file:
            time_str = time.strftime("%H:%M:%S", time.localtime(now))
            milli = int((now % 1) * 1000)
            with open(self.history_file, "a") as f:
                f.write(f"[{time_str}.{milli:03d}] {action_type}: {description}\n")

    # ---------------- MQTT ---------------- #

    def connect_mqtt(self):
        try:
            self.mqtt_client.connect(self.broker, 1883, 60)
            self.mqtt_client.loop_start()
            print(f"Connected to MQTT broker at {self.broker}")
        except Exception as e:
            print(f"Failed to connect to MQTT: {e}")

    def publish_movement(self, status: str, confidence: float):
        now = time.time()
        # Only force publish movement commands, and do it much slower (every 0.5s) to avoid overwhelming the ESP8266 buffer
        force_publish = (status in ["LEFT", "RIGHT"]) and (now - self.last_publish_time > 0.5)

        if status != self.current_state or force_publish:
            if status != self.current_state:
                print(f"Published: {status}")
                if getattr(self, 'history_file', None):
                    self.record_action("MOTOR_COMMAND", f"Published: {status} (conf: {confidence:.2f})")
            self.current_state = status
            self.last_publish_time = now
            payload = {
                "status": status,
                "confidence": round(float(confidence), 2),
                "timestamp": int(now)
            }
            self.mqtt_client.publish(self.topic_movement, json.dumps(payload))
            
            # Log to CSV
            try:
                with open(self.log_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    dt_str = datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S')
                    writer.writerow([now, dt_str, self.selected_name if self.is_locked else "None", round(float(confidence), 2), status])
            except Exception as e:
                print(f"Failed to write log: {e}")

    def publish_heartbeat(self):
        now = time.time()
        if now - self.last_heartbeat > 5:
            payload = {
                "node": "pc",
                "status": "ONLINE",
                "timestamp": int(now)
            }
            self.mqtt_client.publish(self.topic_heartbeat, json.dumps(payload))
            self.last_heartbeat = now

    # ---------------- CORE LOGIC ---------------- #

    def process_frame(self, frame: np.ndarray):
        H, W = frame.shape[:2]
        faces = self.detector.detect(frame)

        for f in faces:
            aligned, _ = align_face_5pt(frame, f.kps, out_size=(112, 112))
            f.emb = self.embedder.embed(aligned)
            f.mr = self.matcher.match(f.emb)
            f.name = f.mr.name if f.mr.accepted else "Unknown"
            f.dist = f.mr.distance

        locked_face_found = False
        target_f = None

        # ---------------- NO FACE DETECTION ---------------- #
        if not faces:  # No faces detected at all
            if not self.searching:
                now = time.time()
                if self.no_face_start_time == 0:
                    self.no_face_start_time = now
                elif now - self.no_face_start_time > self.no_face_timeout:
                    self.searching = True
                    self.search_start_time = now
                    self.no_face_start_time = 0
                    print("Entering SEARCH mode - no faces detected")
            
            if self.searching:
                elapsed = time.time() - self.search_start_time
                if elapsed < self.search_duration:
                    movement_status = "SCAN"
                    confidence = 0.0
                else:
                    # Continue searching until face is found
                    self.search_start_time = time.time()
                    movement_status = "SCAN"
                    confidence = 0.0
        else:
            # Faces detected, reset no-face timer
            self.no_face_start_time = 0
            if self.searching:
                self.searching = False
                print("Face detected - exiting search mode")

        # ---------------- LOCK MATCH ---------------- #
        for f in faces:
            if f.mr.accepted and f.name == self.selected_name:
                locked_face_found = True
                target_f = f
                self.is_locked = True
                self.searching = False  # stop search
                self.last_seen_time = time.time()
                if not self.history_file:
                    self.start_history_logging()
                break

        # ---------------- LOCK LOST ---------------- #
        if not locked_face_found and self.is_locked:
            now = time.time()
            if now - self.last_seen_time > self.lock_timeout:
                self.is_locked = False
                self.record_action("LOCK_RELEASE", "Face lost for too long")
                self.history_file = None
                self.smooth_box = None
                if not self.searching:
                    self.searching = True
                    self.search_start_time = time.time()
                    print("Entering SEARCH mode")

        if self.searching:
            movement_status = "SCAN"
            confidence = 0.0
        elif self.is_locked and not locked_face_found:
            # Face momentarily lost but within lock_timeout, hold position
            movement_status = "STOP"
            confidence = 0.5
        else:
            movement_status = "SCAN"
            confidence = 0.0

        # ---------------- TRACKING ---------------- #
        if target_f:
            curr_box = np.array([target_f.x1, target_f.y1, target_f.x2, target_f.y2], dtype=np.float32)
            if self.smooth_box is None:
                self.smooth_box = curr_box
            else:
                self.smooth_box = self.ema_alpha * self.smooth_box + (1.0 - self.ema_alpha) * curr_box

            curr_centroid = np.array([
                (self.smooth_box[0] + self.smooth_box[2])/2,
                (self.smooth_box[1] + self.smooth_box[3])/2
            ])
            self.prev_centroid = curr_centroid

            norm_x = curr_centroid[0] / W
            
            # Swapped LEFT and RIGHT to match physical servo orientation
            # so that when the user moves right, the servo moves right.
            if norm_x < 0.35:
                movement_status = "RIGHT"
            elif norm_x > 0.65:
                movement_status = "LEFT"
            else:
                movement_status = "STOP"

            confidence = 1.0 - target_f.dist if target_f.mr.accepted else 0.5

        # ---------------- SEARCH BEHAVIOR ---------------- #
        # This section is now handled above in NO FACE DETECTION
        pass

        self.publish_movement(movement_status, confidence)
        self.publish_heartbeat()

        return target_f, faces

    # ---------------- CONTROL ---------------- #

    def set_selected_name(self, name: str):
        with self.lock_input:
            if name != self.selected_name:
                print(f"Switching lock from '{self.selected_name}' -> '{name}'")
                self.selected_name = name
                self.is_locked = False
                self.searching = False
                self.history = []
                self.history_file = None
                self.smooth_box = None
                self.prev_centroid = None

    # ---------------- TERMINAL INPUT THREAD ---------------- #
    def terminal_input_loop(self):
        while True:
            enrolled_faces = sorted(self.matcher.db.keys())
            faces_list_str = ", ".join(enrolled_faces) if enrolled_faces else "None"
            new_name = input(f"\n[Enrolled Faces: {faces_list_str}]\nEnter a new face to lock (or 'q' to quit): ").strip()
            if new_name.lower() == 'q':
                print("Exiting terminal input thread.")
                break
            if new_name in self.matcher.db:
                self.set_selected_name(new_name)
                if self.selected_name == new_name:
                    print(f"✅ Successfully set target face to '{new_name}'.")
            else:
                print(f"❌ Name '{new_name}' not found in database.")


# ---------------- MAIN ---------------- #

def main():
    db_path = Path("data/db/face_db.npz")
    broker = '157.173.101.159'

    team_id = 'third_team'
    system = FaceLockingMQTT(db_path, team_id, broker)
    system.connect_mqtt()

    # Start terminal input in background
    input_thread = threading.Thread(target=system.terminal_input_loop, daemon=True)
    input_thread.start()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Camera not available")
        return

    names = sorted(system.matcher.db.keys())
    selected_idx = 0
    if names:
        system.set_selected_name(names[selected_idx])

    cv2.namedWindow("Face Locking MQTT", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Face Locking MQTT", 800, 600)

    while True:
        ok, frame = cap.read()
        if not ok: break

        target_f, all_faces = system.process_frame(frame)
        vis = frame.copy()

        for f in all_faces:
            color = (100, 100, 100)
            if f.mr.accepted:
                color = (255, 192, 203)

            is_target = target_f and f.x1 == target_f.x1 and f.y1 == target_f.y1

            if is_target:
                color = (0, 255, 0) if system.is_locked else (0, 255, 255)
                bx = system.smooth_box.astype(int) if system.smooth_box is not None else [f.x1, f.y1, f.x2, f.y2]
                cv2.rectangle(vis, (bx[0], bx[1]), (bx[2], bx[3]), color, 3)
                cv2.putText(vis, f"{system.current_state}", (bx[0], bx[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), color, 1)

        cv2.putText(vis, f"State: {system.current_state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Face Locking MQTT", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('n') and names:
            selected_idx = (selected_idx + 1) % len(names)
            system.set_selected_name(names[selected_idx])
        elif key == ord('p') and names:
            selected_idx = (selected_idx - 1) % len(names)
            system.set_selected_name(names[selected_idx])

    cap.release()
    cv2.destroyAllWindows()
    system.mqtt_client.loop_stop()
    system.mqtt_client.disconnect()


if __name__ == "__main__":
    main()