import cv2
import os
import shutil
import numpy as np
import mysql.connector
from datetime import datetime
from ultralytics import YOLO

# ===================================================
# CONFIGURABLE VARIABLES
# ===================================================
IS_CLIENT = False  # Set True if running on a remote client with SSH
if IS_CLIENT:
    import paramiko
    from scp import SCPClient

# Input source
USE_CAMERA = True                    # False = use test video
CAMERA_INDEX = 0
VIDEO_PATH = r"test_videos/Top_Corner.mp4"

# Lecture Hall & DB
LECTURE_HALL_NAME = "LH2"
BUILDING = "KE Block"

DB_USER = "proctoring_user"
DB_PASSWORD = "murali"
DB_NAME = "proctoring_db"

# Video dimensions
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

POSE_MODEL_PATH = "yolov8n-pose.pt"
ACTION_NAME = "Hand Raised"

# Number of consecutive frames needed before saving malpractice
HAND_RAISE_THRESHOLD = 5

# Output folder (integrated with Django)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_ROOT = os.path.join(BASE_DIR, "media")
os.makedirs(MEDIA_ROOT, exist_ok=True)

# ===================================================
# DATABASE SETUP
# ===================================================
if IS_CLIENT:
    hostname, username, password_ssh = "172.16.30.203", "SHRUTI S", "1234shibu"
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

# Fetch related lecture hall ID for foreign key insert
cursor.execute(
    "SELECT id FROM app_lecturehall WHERE hall_name=%s AND building=%s LIMIT 1",
    (LECTURE_HALL_NAME, BUILDING)
)
hall_result = cursor.fetchone()
hall_id = hall_result[0] if hall_result else None

# ===================================================
# LOAD YOLO POSE MODEL
# ===================================================
pose_model = YOLO(POSE_MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX if USE_CAMERA else VIDEO_PATH)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# ===================================================
# HELPER FUNCTIONS
# ===================================================
def is_hand_raised(keypoints, conf=None):
    """
    Detect if either hand is raised:
    - Wrist significantly above shoulders (>30% torso height)
    - Elbow also above shoulder
    - Both wrist/elbow must have high confidence if available
    """
    try:
        if keypoints is None or len(keypoints) < 11:
            return False

        # Extract important joints: shoulders, elbows, wrists
        l_sh, r_sh, l_el, r_el, l_wr, r_wr = keypoints[5:11]

        # Skip if missing
        critical = [l_sh, r_sh, l_el, r_el, l_wr, r_wr]
        if any(pt is None or np.all(pt == 0) for pt in critical):
            return False

        # Confidence filter: must be at least 0.6
        if conf is not None and len(conf) >= 11:
            for idx in [5, 6, 7, 8, 9, 10]:
                if conf[idx] < 0.6:
                    return False

        # Shoulder line: lower y = higher in image
        shoulder_y = min(l_sh[1], r_sh[1])
        torso_height = abs(l_sh[1] - r_sh[1]) + 100  # fallback scale

        # Require wrist at least 30% torso height above shoulders
        raise_gap = 0.3 * torso_height

        # Left arm raised?
        left_raise = (l_wr[1] < shoulder_y - raise_gap) and (l_el[1] < shoulder_y)
        # Right arm raised?
        right_raise = (r_wr[1] < shoulder_y - raise_gap) and (r_el[1] < shoulder_y)

        return left_raise or right_raise

    except Exception as e:
        print(f"[WARN] Hand raise check error: {e}")
        return False


def save_malpractice(local_temp, now):
    """
    Save malpractice detection video into media/ and log into DB.
    """
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    proof_filename = f"handraise_{timestamp}.mp4"
    destination = os.path.join(MEDIA_ROOT, proof_filename)

    if os.path.exists(local_temp):
        shutil.copy(local_temp, destination)
        print(f"✅ Saved proof: {destination}")

        # Remote upload for IS_CLIENT true
        if IS_CLIENT:
            scp.put(local_temp, f"./DetectSus/media/{proof_filename}")

        # Insert DB record
        sql = """INSERT INTO app_malpraticedetection
                 (date, time, malpractice, proof, lecture_hall_id, verified, is_malpractice)
                 VALUES (%s, %s, %s, %s, %s, %s, %s)"""
        values = (
            now.date().isoformat(),
            now.time().strftime("%H:%M:%S"),
            ACTION_NAME,
            proof_filename,
            hall_id,
            0,
            1,
        )
        cursor.execute(sql, values)
        db.commit()
    else:
        print("⚠️ Temp proof missing, not saved.")

# ===================================================
# MAIN LOOP
# ===================================================
mal_count = 0
recording = False
out = None

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        now = datetime.now()

        # Overlay time & hall info
        cv2.putText(
            frame, f"{now:%a | %d-%m-%Y | %I:%M:%S %p}",
            (50, 100), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2
        )
        cv2.putText(
            frame, f"{LECTURE_HALL_NAME} | {BUILDING}",
            (50, FRAME_HEIGHT - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )

        # Run YOLO pose inference
        results = pose_model(frame)
        hand_this_frame = False

        for result in results:
           if result.keypoints is not None:
                kpts = result.keypoints.xy.cpu().numpy()
                confs = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else []
           else:
                kpts, confs = [], []

           for i, kp in enumerate(kpts):
                # Check detection
                conf_single = confs[i] if len(confs) > i else None
                if is_hand_raised(kp, conf_single):
                    mal_count += 1
                    hand_this_frame = True
                    cv2.putText(frame, ACTION_NAME+"!", (850, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    for x, y in kp[6:11]:
                        cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)
                else:
                    for x, y in kp[6:11]:
                        cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)

                # Draw remaining kpts green
                for x, y in list(kp[:6]) + list(kp[11:]):
                    cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)

        # Start new recording if signal found
        if mal_count >= 1 and not recording:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter("output_handraise.mp4", fourcc, 30, (FRAME_WIDTH, FRAME_HEIGHT))
            recording = True

        if recording and out:
            out.write(frame)

        # If no longer hand raised -> finalize or discard
        if not hand_this_frame:
            if mal_count >= HAND_RAISE_THRESHOLD:
                if recording and out:
                    out.release()
                save_malpractice("output_handraise.mp4", now)
            else:
                # discard short signals
                if recording and out:
                    out.release()
                if os.path.exists("output_handraise.mp4"):
                    os.remove("output_handraise.mp4")
            mal_count, recording, out = 0, False, None

        # Display
        cv2.imshow("Exam Monitoring - Hand Raise", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("⛔ Interrupted, finalizing...")
    if mal_count >= HAND_RAISE_THRESHOLD:
        if recording and out:
            out.release()
        save_malpractice("output_handraise.mp4", now)

finally:
    cap.release()
    if recording and out:
        out.release()
    if IS_CLIENT:
        scp.close()
        ssh.close()
    cv2.destroyAllWindows()