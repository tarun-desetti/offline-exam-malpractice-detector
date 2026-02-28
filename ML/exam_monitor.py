# -*- coding: utf-8 -*-
"""
=====================================================================================
    SMART INDIA HACKATHON 2024 - FINAL UNIFIED MALPRACTICE DETECTOR
-------------------------------------------------------------------------------------
    This file integrates 8 separate detectors into one unified monitoring system:

    - Leaning
    - Hand Raise
    - Passing Paper
    - Turning Back
    - Mobile Detection (Front, Top, Corner)

    VISUAL LEGEND:
    🟢 Green dots    → safe posture
    🔴 Red dots      → detected malpractice posture
    🟧 Orange box    → detected mobile phone
    🔵 Blue dots     → wrist highlights for paper passing
=====================================================================================
"""

# ========================
# IMPORTS
# ========================
import cv2
import os
import shutil
import numpy as np
import mysql.connector
from datetime import datetime
from ultralytics import YOLO
from pathlib import Path
import logging

# Set up logging for better debugging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ========================
# CONFIGURATION
# ========================

# Input source
USE_CAMERA = True                      # True=Live webcam, False=Recorded exam video
CAMERA_INDEX = 0
# IMPORTANT: Use a raw string or double backslashes for Windows paths
VIDEO_PATH = r"C:\X_SIH\myppp\DetectSus---Real-Time-Malpractice-Detection-System-in-Classrooms-using-Computer-Vision\exam_hall_real (online-video-cutter.com) (1).mp4"

# Frame properties
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Database Setup
# Note: Hardcoded credentials are for local development only. For production,
# consider using environment variables for security.
DB_USER, DB_PASSWORD, DB_NAME = "proctoring_user", "murali", "proctoring_db"
LECTURE_HALL = "LH2"
BUILDING = "KE Block"

# Models - Ensure these files exist in the same directory as the script.
POSE_MODEL = "yolov8n-pose.pt"
MOBILE_MODEL = "yolo11m.pt"

# Save malpractice proofs in ROOT media folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEDIA_DIR = PROJECT_ROOT / "media"
MEDIA_DIR.mkdir(exist_ok=True)

# Frame thresholds
LEANING_TH = 4
HANDRAISE_TH = 5
PASSING_TH = 4
TURNING_TH = 5
MOBILE_TH = 3

# ========================
# DATABASE CONNECTION
# ========================
db_connection = None
cursor = None
try:
    db_connection = mysql.connector.connect(
        host="localhost",
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )
    cursor = db_connection.cursor()
    logging.info("✅ Database connection successful.")
except mysql.connector.Error as e:
    logging.error(f"❌ Database connection failed: {e}")
    # The script can't log to the DB without a connection.
    # It will continue to run but won't save DB entries.

# ========================
# DB + Proof Saving Helpers
# ========================
def log_event(action: str, proof_file: str):
    """Insert an event into DB."""
    if not db_connection or not cursor:
        logging.warning(f"Skipping DB log for '{action}': No database connection.")
        return

    try:
        now = datetime.now()
        cursor.execute("SELECT id FROM app_lecturehall WHERE hall_name=%s AND building=%s LIMIT 1",
                       (LECTURE_HALL, BUILDING))
        row = cursor.fetchone()
        hall_id = row[0] if row else None

        sql = """INSERT INTO app_malpraticedetection 
                 (date, time, malpractice, proof, lecture_hall_id, verified, is_malpractice)
                 VALUES (%s,%s,%s,%s,%s,%s,%s)"""
        cursor.execute(sql, (
            now.date().isoformat(),
            now.time().strftime("%H:%M:%S"),
            action,
            proof_file,
            hall_id,
            0, 1
        ))
        db_connection.commit()
        logging.info(f"💾 Logged '{action}' to database.")
    except mysql.connector.Error as e:
        logging.error(f"❌ Failed to log event to DB: {e}")

def save_proof(temp_file: str, action: str) -> str:
    """Save temp proof with malpractice name into /media/."""
    try:
        now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        final = f"{action.replace(' ', '_').lower()}_{now}.mp4"
        dest = MEDIA_DIR / final
        shutil.copy(temp_file, dest)
        logging.info(f"✅ Saved proof video: {dest}")
        os.remove(temp_file)  # Clean up temp file
        return str(final)
    except Exception as e:
        logging.error(f"❌ Failed to save proof video from '{temp_file}': {e}")
        return ""

# =====================================================================================
# DETECTOR BASE CLASS
# =====================================================================================
class BaseDetector:
    def __init__(self, label: str, temp_file: str, threshold: int, text_y: int):
        self.label = label
        self.temp_file = temp_file
        self.threshold = threshold
        self.text_y = text_y
        self.active = False
        self.frames = 0
        self.writer = None

    def start_detection(self, frame, color=(0, 0, 255)):
        """Starts or continues recording a video of the malpractice."""
        if not self.active:
            self.active = True
            self.frames = 1
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(self.temp_file, fourcc, 20.0, (FRAME_WIDTH, FRAME_HEIGHT))
            logging.info(f"🎬 Started recording for '{self.label}'.")
        else:
            self.frames += 1
        
        # Overlay the detection label on the frame being recorded
        if self.writer:
            cv2.putText(frame, f"{self.label} Detected", (50, self.text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            self.writer.write(frame)

    def finish_detection(self):
        """Finalizes the video recording and logs the event if the threshold is met."""
        if self.active:
            self.active = False
            if self.writer:
                self.writer.release()
                self.writer = None
            
            if self.frames >= self.threshold:
                proof_file = save_proof(self.temp_file, self.label)
                if proof_file:
                    log_event(self.label, proof_file)
            else:
                if os.path.exists(self.temp_file):
                    os.remove(self.temp_file)
                    logging.info(f"🗑️ Discarded short video for '{self.label}'.")
            
            self.frames = 0

    def check(self, frame, results):
        """This method should be overridden by child classes."""
        raise NotImplementedError("Each detector must implement its own check() method.")

# =====================================================================================
# POSE-BASED DETECTORS
# =====================================================================================
class LeaningDetector(BaseDetector):
    def __init__(self):
        super().__init__("Leaning", "lean_tmp.mp4", LEANING_TH, 60)
    
    def is_leaning(self, kp):
        """Checks for leaning posture based on head/shoulder position and angle."""
        if len(kp) < 7: return False
        nose, l_eye, r_eye, _, _, l_sh, r_sh = kp[:7]
        if np.all(l_eye == 0) or np.all(r_eye == 0) or np.all(l_sh == 0) or np.all(r_sh == 0): return False
        
        shoulder_mid_x = (l_sh[0] + r_sh[0]) / 2
        head_mid_x = (l_eye[0] + r_eye[0]) / 2
        
        return abs(head_mid_x - shoulder_mid_x) > 60

    def check(self, frame, results):
        flag = False
        for r in results:
            kpts = r.keypoints.xy.cpu().numpy() if r.keypoints else []
            for kp in kpts:
                color = (0, 255, 0)  # Green for safe
                if self.is_leaning(kp):
                    flag = True
                    color = (0, 0, 255)  # Red for malpractice
                for x, y in kp[:6]:
                    cv2.circle(frame, (int(x), int(y)), 5, color, -1)
        
        if flag:
            self.start_detection(frame, color=(0, 0, 255))
        else:
            self.finish_detection()
        return frame

class HandRaiseDetector(BaseDetector):
    def __init__(self):
        super().__init__("Hand Raise", "hand_tmp.mp4", HANDRAISE_TH, 95)
    
    def is_raise(self, kp, confs):
        """
        Detect if either hand is raised:
        - Wrist significantly above shoulders (>30% torso height)
        - Elbow also above shoulder
        - Both wrist/elbow must have high confidence if available
        """
        try:
            if kp is None or len(kp) < 11:
                return False

            # Extract important joints: shoulders, elbows, wrists
            l_sh, r_sh, l_el, r_el, l_wr, r_wr = kp[5:11]

            # Skip if missing
            critical = [l_sh, r_sh, l_el, r_el, l_wr, r_wr]
            if any(pt is None or np.all(pt == 0) for pt in critical):
                return False

            # Confidence filter: must be at least 0.6
            if confs is not None and len(confs) >= 11:
                for idx in [5, 6, 7, 8, 9, 10]:
                    if confs[idx] < 0.6:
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
            logging.error(f"[WARN] Hand raise check error: {e}")
            return False
    
    def check(self, frame, results):
        flag = False
        for r in results:
            kpts = r.keypoints.xy.cpu().numpy() if r.keypoints else []
            confs = r.keypoints.conf.cpu().numpy() if r.keypoints and r.keypoints.conf is not None else None
            for kp in kpts:
                color = (0, 255, 0)
                if self.is_raise(kp, confs):
                    flag = True
                    color = (0, 0, 255)
                
                # Draw keypoints for hand/arm for visual debugging
                for x, y in kp[5:11]:
                    cv2.circle(frame, (int(x), int(y)), 5, color, -1)
        
        if flag:
            self.start_detection(frame, color=(0, 0, 255))
        else:
            self.finish_detection()
        return frame

class PassingPaperDetector(BaseDetector):
    def __init__(self):
        super().__init__("Passing Paper", "pass_tmp.mp4", PASSING_TH, 130)

    def detect_passing(self, wrists):
        """
        Checks for close proximity of wrists between different individuals.
        The thresholds have been made stricter to prevent false positives.
        """
        threshold = 100  # Reduced from 120 for higher precision
        max_vert = 50    # Reduced from 60 for higher precision
        for i in range(len(wrists)):
            for j in range(i + 1, len(wrists)):
                w1_left, w1_right = wrists[i]
                w2_left, w2_right = wrists[j]
                
                # Check for close proximity of wrists from different people
                if np.linalg.norm(w1_left - w2_right) < threshold and abs(w1_left[1] - w2_right[1]) < max_vert: return True
                if np.linalg.norm(w1_right - w2_left) < threshold and abs(w1_right[1] - w2_left[1]) < max_vert: return True
        return False

    def check(self, frame, results):
        wrists = []
        flag = False
        for r in results:
            kpts = r.keypoints.xy.cpu().numpy() if r.keypoints else []
            for kp in kpts:
                if len(kp) >= 11:
                    wrists.append([kp[9], kp[10]])
        
        if self.detect_passing(wrists):
            flag = True
        
        if flag:
            self.start_detection(frame, color=(255, 0, 0))
        else:
            self.finish_detection()
        
        for w_pair in wrists:
            for w in w_pair:
                cv2.circle(frame, (int(w[0]), int(w[1])), 5, (255, 0, 0), -1)
        
        return frame

class TurningBackDetector(BaseDetector):
    def __init__(self):
        super().__init__("Turning Back", "turn_tmp.mp4", TURNING_TH, 165)
    
    def is_turning(self, kp, confs):
        """Determines if a person is facing away from the camera by checking facial keypoint confidence."""
        if confs is None or len(confs) < 5:
            return False

        face_kp_indices = [0, 1, 2, 3, 4]
        # FIX: The original code used a generator expression that could fail if confs was a 2D array.
        # This corrected version performs a vectorized operation, which is safer and more efficient.
        face_confs = confs[face_kp_indices]
        low_confidence_count = (face_confs < 0.2).sum()
        
        return low_confidence_count >= 4
        
    def check(self, frame, results):
        flag = False
        for r in results:
            kpts = r.keypoints.xy.cpu().numpy() if r.keypoints else []
            confs = r.keypoints.conf.cpu().numpy() if r.keypoints and r.keypoints.conf is not None else None
            for kp in kpts:
                color = (0, 255, 0)
                if self.is_turning(kp, confs):
                    flag = True
                    color = (255, 0, 0)
                
                for x, y in kp:
                    if x > 0 and y > 0:
                        cv2.circle(frame, (int(x), int(y)), 5, color, -1)
        
        if flag:
            self.start_detection(frame, color=(255, 0, 0))
        else:
            self.finish_detection()
        return frame

# =====================================================================================
# OBJECT DETECTION
# =====================================================================================
class MobileDetector(BaseDetector):
    def __init__(self, label, ypos):
        super().__init__(label, f"mobile_{label}_tmp.mp4", MOBILE_TH, ypos)
    
    def check(self, frame, results):
        flag = False
        for r in results:
            if r.boxes is None: continue
            for box in r.boxes:
                if int(box.cls) == 67:
                    flag = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                    cv2.putText(frame, "Mobile", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        
        if flag:
            self.start_detection(frame, color=(0, 165, 255))
        else:
            self.finish_detection()
        return frame

# =====================================================================================
# MAIN LOOP
# =====================================================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX if USE_CAMERA else VIDEO_PATH)
    if not cap.isOpened():
        logging.error(f"❌ Could not open video source: {CAMERA_INDEX if USE_CAMERA else VIDEO_PATH}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    # Initialize models once to prevent repeated loading
    try:
        pose_model = YOLO(POSE_MODEL)
        mobile_model = YOLO(MOBILE_MODEL)
        logging.info("✅ AI models loaded successfully.")
    except Exception as e:
        logging.error(f"❌ Failed to load AI models. Make sure '{POSE_MODEL}' and '{MOBILE_MODEL}' are in the correct directory. Error: {e}")
        cap.release()
        return

    detectors = [
        LeaningDetector(),
        HandRaiseDetector(),
        PassingPaperDetector(),
        TurningBackDetector(),
        MobileDetector("Mobile-Front", 200),
        MobileDetector("Mobile-Top", 235),
        MobileDetector("Mobile-Corner", 270)
    ]
    
    logging.info("🚀 Starting unified exam monitor. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            logging.warning("End of video stream or cannot read frame. Exiting.")
            break
        
        # Resize frame once at the start of the loop
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Run AI models only ONCE per frame
        pose_results = pose_model(frame_rgb, verbose=False)
        mobile_results = mobile_model(frame_rgb, verbose=False)

        # Overlay header
        now = datetime.now()
        cv2.putText(frame, f"{now:%a | %d-%m-%Y | %I:%M:%S %p}", (50, 30), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"{LECTURE_HALL} | {BUILDING}", (50, FRAME_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Run all detectors using the pre-computed results
        for det in detectors:
            if isinstance(det, MobileDetector):
                frame = det.check(frame, mobile_results)
            else:
                frame = det.check(frame, pose_results)

        cv2.imshow("Unified Exam Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    if db_connection:
        db_connection.close()
        logging.info("Database connection closed.")

if __name__ == "__main__":
    main()