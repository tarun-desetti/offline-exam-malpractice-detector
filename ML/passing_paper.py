import cv2
import os
import shutil
import numpy as np
import mysql.connector
from datetime import datetime
from ultralytics import YOLO

# ========================
# CONFIG
# ========================
IS_CLIENT = False  # Set True if running on remote client

if IS_CLIENT:
    import paramiko
    from scp import SCPClient

USE_CAMERA = False
CAMERA_INDEX = 0
VIDEO_PATH = "C:\X_SIH\myppp\SUPER-DETECT_SIH_PROJECT\sample.mp4"   # CCTV footage

LECTURE_HALL_NAME = "LH2"
BUILDING = "KE Block"

DB_USER = "proctoring_user"
DB_PASSWORD = "murali"
DB_NAME = "proctoring_db"

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

POSE_MODEL_PATH = "yolov8n-pose.pt"
# Django's media root (adjusted for integration)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_ROOT = os.path.join(BASE_DIR, "media")
os.makedirs(MEDIA_ROOT, exist_ok=True)

ACTION_NAME = "Passing Paper"
PASS_THRESHOLD = 3 # Consecutive frames before finalizing record

# ========================
# DB & REMOTE SETUP
# ========================
if IS_CLIENT:
    # Example SSH config
    hostname = "192.168.53.145"
    username = "SHRUTI S"
    password_ssh = "1234shibu"

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname, port=22, username=username, password=password_ssh)

    scp = SCPClient(ssh.get_transport())
    db = mysql.connector.connect(
        host=hostname, port=3306,
        user=DB_USER, password=DB_PASSWORD,
        database=DB_NAME
    )
else:
    db = mysql.connector.connect(
        host="localhost",
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )

cursor = db.cursor()

# ========================
# HELPER FUNCTIONS
# ========================
def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def detect_passing_paper(wrists):
    """Detect passing paper by comparing wrist positions across people."""
    threshold = 130
    min_self_wrist_dist = 100
    max_vertical_diff = 100
    close_pairs, detected = [], False

    for i, host in enumerate(wrists):
        if calculate_distance(*host) < min_self_wrist_dist:
            continue
        for j in range(i + 1, len(wrists)):
            other = wrists[j]
            pairings = [
                (host[0], other[0]), (host[0], other[1]),
                (host[1], other[0]), (host[1], other[1])
            ]
            for w_a, w_b in pairings:
                if w_a[0] == 0.0 or w_b[0] == 0.0:   # missing points
                    continue
                if abs(w_a[1] - w_b[1]) > max_vertical_diff:
                    continue
                if calculate_distance(w_a, w_b) < threshold:
                    close_pairs.append((i, j))
                    detected = True
    return detected, close_pairs

def save_proof_and_log(local_temp, now, hall_id):
    """Save the malpractice video proof & log into DB."""
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    proof_filename = f"passingpaper_{timestamp}.mp4"
    dest_path = os.path.join(MEDIA_ROOT, proof_filename)

    if os.path.exists(local_temp):
        shutil.copy(local_temp, dest_path)
        print(f"✅ Proof saved: {dest_path}")
        if IS_CLIENT:
            remote_dest = f"./DetectSus/media/{proof_filename}"
            scp.put(local_temp, remote_dest)

        # Insert into DB
        sql = """INSERT INTO app_malpraticedetection 
                 (date, time, malpractice, proof, lecture_hall_id, verified, is_malpractice)
                 VALUES (%s, %s, %s, %s, %s, %s, %s)"""
        values = (now.date().isoformat(), now.time().strftime("%H:%M:%S"),
                  ACTION_NAME, proof_filename, hall_id, 0, 1)
        cursor.execute(sql, values)
        db.commit()
    else:
        print(f"⚠️ Temp file missing: {local_temp}")

# ========================
# LOAD YOLO + VIDEO
# ========================
pose_model = YOLO(POSE_MODEL_PATH)
cap = cv2.VideoCapture(CAMERA_INDEX if USE_CAMERA else VIDEO_PATH)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

cursor.execute(
    "SELECT id FROM app_lecturehall WHERE hall_name = %s AND building = %s LIMIT 1",
    (LECTURE_HALL_NAME, BUILDING)
)
hall = cursor.fetchone()
hall_id = hall[0] if hall else None

# ========================
# MAIN LOOP
# ========================
malpractice, video_control, out = 0, 0, None

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # Overlay info
        now = datetime.now()
        cv2.putText(frame, f"{now:%a | %d-%m-%Y | %I:%M:%S %p}",
                    (50, 100), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(frame, f"{LECTURE_HALL_NAME} | {BUILDING}",
                    (50, FRAME_HEIGHT - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Pose detection
        results = pose_model(frame)
        wrist_positions, all_keypoints = [], []
        for r in results:
            kpts = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else []
            if len(kpts) == 0: continue
            all_keypoints.append(kpts)
            for kp in kpts:
                if len(kp) >= 11:
                    wrist_positions.append([kp[9], kp[10]])

        passing_detected, close_pairs = detect_passing_paper(wrist_positions)
        if passing_detected:
            malpractice += 1
            cv2.putText(frame, ACTION_NAME + "!", (850, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Finalize proof when threshold reached
        if not passing_detected:
            if malpractice >= PASS_THRESHOLD:
                if video_control == 1 and out:
                    out.release()
                save_proof_and_log("output_passingpaper.mp4", now, hall_id)
            malpractice, video_control = 0, 0
        else:
            # Start recording if not already
            if video_control == 0:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = cv2.VideoWriter("output_passingpaper.mp4", fourcc, 30, (FRAME_WIDTH, FRAME_HEIGHT))
                video_control = 1
            if out:
                out.write(frame)

        cv2.imshow("Exam Monitoring - Passing Paper", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("⚠️ Interrupted by user. Saving unfinished clips if any...")
    if malpractice >= PASS_THRESHOLD:
        if out: out.release()
        save_proof_and_log("output_passingpaper.mp4", now, hall_id)

finally:
    cap.release()
    if out:
        out.release()
    if IS_CLIENT:
        scp.close()
        ssh.close()
    cv2.destroyAllWindows()