# -*- coding: utf-8 -*-
"""
Unified Malpractice Detector - Keypoints-only, optimized with green & red dots
"""
import cv2
import os
import shutil
import uuid
import logging
import numpy as np
import mysql.connector
from datetime import datetime
from ultralytics import YOLO
from pathlib import Path

# -----------------------
# Logging
# -----------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("exam_monitor.log", encoding="utf-8")]
)

def log(msg, level="info"):
    getattr(logging, level)(msg)

# -----------------------
# Config
# -----------------------
USE_CAMERA = False
CAMERA_INDEX = 0
VIDEO_PATH = r"C:\X_SIH\myppp\SUPER-DETECT_SIH_PROJECT\exam_hall_real (online-video-cutter.com) (1).mp4"

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

DB_USER, DB_PASSWORD, DB_NAME = "proctoring_user", "murali", "proctoring_db"
LECTURE_HALL = "LH2"
BUILDING = "KE Block"

POSE_MODEL = "yolov8n-pose.pt"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEDIA_DIR = PROJECT_ROOT / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

LEANING_TH = 4
HANDRAISE_TH = 5
PASSING_TH = 6  # increased to reduce false positives
TURNING_TH = 5

# -----------------------
# DB connection
# -----------------------
db_connection = None
cursor = None
try:
    db_connection = mysql.connector.connect(
        host="localhost",
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        autocommit=False
    )
    cursor = db_connection.cursor()
    log("✅ Database connection successful.")
except mysql.connector.Error as e:
    log(f"❌ Database connection failed: {e}", "error")

# -----------------------
# Helpers: save & log
# -----------------------
def save_proof(temp_file: str, action: str) -> str:
    try:
        now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        unique = uuid.uuid4().hex[:6]
        final_name = f"{action.replace(' ', '_').lower()}_{now}_{unique}.mp4"
        dest = MEDIA_DIR / final_name
        shutil.move(temp_file, dest)
        log(f"✅ Saved proof video: {dest}")
        return final_name
    except Exception as e:
        log(f"❌ Failed to save proof video: {e}", "error")
        if os.path.exists(temp_file):
            os.remove(temp_file)
        return ""

def log_event(action: str, proof_file: str):
    if not db_connection or not cursor:
        log(f"Skipping DB log for '{action}' (no DB).", "warning")
        return
    try:
        now = datetime.now()
        cursor.execute(
            "SELECT id FROM app_lecturehall WHERE hall_name=%s AND building=%s LIMIT 1",
            (LECTURE_HALL, BUILDING),
        )
        row = cursor.fetchone()
        hall_id = row[0] if row else None
        sql = """
            INSERT INTO app_malpraticedetection
            (date, time, malpractice, proof, lecture_hall_id, verified, is_malpractice)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
        """
        cursor.execute(sql, (
            now.date().isoformat(),
            now.time().strftime("%H:%M:%S"),
            action,
            proof_file,
            hall_id,
            0,
            1
        ))
        db_connection.commit()
        log(f"💾 Logged '{action}' to DB.")
    except mysql.connector.Error as e:
        log(f"❌ DB insert failed: {e}", "error")
        db_connection.rollback()

# -----------------------
# Utility: keypoints & bboxes
# -----------------------
def bbox_from_kp(kp, pad=10):
    xs = [p[0] for p in kp if p[0] > 0]
    ys = [p[1] for p in kp if p[1] > 0]
    if not xs or not ys:
        return None
    x1 = int(max(0, min(xs)-pad))
    y1 = int(max(0, min(ys)-pad))
    x2 = int(min(FRAME_WIDTH-1, max(xs)+pad))
    y2 = int(min(FRAME_HEIGHT-1, max(ys)+pad))
    return (x1,y1,x2,y2)

def highlight_keypoints(frame, kp, is_malpractice=True, start_idx=0, end_idx=None):
    color = (0,0,255) if is_malpractice else (0,255,0)  # red=malpractice, green=normal
    points = kp[start_idx:end_idx] if end_idx else kp[start_idx:]
    for x,y in points:
        if x>0 and y>0:
            cv2.circle(frame,(int(x),int(y)),5,color,-1)

# -----------------------
# Base Detector
# -----------------------
class BaseDetector:
    def __init__(self, label:str, threshold:int, text_y:int):
        self.label = label
        self.threshold = threshold
        self.text_y = text_y
        self.active = False
        self.frames = 0
        self.temp_file = None
        self.writer = None

    def _make_temp_name(self):
        return f"tmp_{self.label}_{uuid.uuid4().hex[:6]}.mp4"

    def start_detection(self, frame):
        if not self.active:
            self.active = True
            self.frames = 1
            self.temp_file = self._make_temp_name()
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(self.temp_file, fourcc, 20.0, (FRAME_WIDTH, FRAME_HEIGHT))
            log(f"🎬 Started recording '{self.label}' -> {self.temp_file}")
        else:
            self.frames +=1
        cv2.putText(frame, f"{self.label} Detected", (50,self.text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),3)
        if self.writer:
            self.writer.write(frame)

    def finish_detection(self):
        if not self.active:
            return
        self.active=False
        try:
            if self.writer:
                self.writer.release()
                self.writer=None
            if self.frames>=self.threshold and self.temp_file and os.path.exists(self.temp_file):
                saved = save_proof(self.temp_file, self.label)
                if saved:
                    log_event(self.label,saved)
            else:
                if self.temp_file and os.path.exists(self.temp_file):
                    os.remove(self.temp_file)
        finally:
            self.frames=0
            self.temp_file=None
            self.writer=None

    def check(self, frame, results):
        raise NotImplementedError

# -----------------------
# Detectors
# -----------------------
class LeaningDetector(BaseDetector):
    def __init__(self):
        super().__init__("Leaning", LEANING_TH, 60)
    def is_leaning(self, kp):
        if kp is None or len(kp)<7:
            return False
        l_sh,r_sh,l_eye,r_eye = kp[5],kp[6],kp[1],kp[2]
        if np.any(l_sh==0) or np.any(r_sh==0) or np.any(l_eye==0) or np.any(r_eye==0):
            return False
        shoulder_mid = (l_sh[0]+r_sh[0])/2
        head_mid = (l_eye[0]+r_eye[0])/2
        return abs(head_mid-shoulder_mid)>50  # stricter threshold
    def check(self, frame, results):
        malpractice=False
        for r in results:
            if not getattr(r,"keypoints",None):
                continue
            kps = r.keypoints.xy.cpu().numpy()
            for kp in kps:
                if self.is_leaning(kp):
                    highlight_keypoints(frame,kp,start_idx=0,end_idx=6,is_malpractice=True)
                    malpractice=True
                else:
                    highlight_keypoints(frame,kp,start_idx=0,end_idx=6,is_malpractice=False)
        if malpractice:
            self.start_detection(frame)
        else:
            self.finish_detection()
        return frame

class HandRaiseDetector(BaseDetector):
    def __init__(self):
        super().__init__("HandRaise", HANDRAISE_TH, 95)
    def is_raise(self,kp):
        if kp is None or len(kp)<11:
            return False
        l_sh,r_sh,l_el,r_el,l_wr,r_wr=kp[5:11]
        if np.any([l_sh,r_sh,l_el,r_el,l_wr,r_wr]==0):
            return False
        return l_wr[1]<l_sh[1]-30 or r_wr[1]<r_sh[1]-30
    def check(self, frame, results):
        malpractice=False
        for r in results:
            if not getattr(r,"keypoints",None):
                continue
            kps = r.keypoints.xy.cpu().numpy()
            for kp in kps:
                if self.is_raise(kp):
                    highlight_keypoints(frame,kp,start_idx=5,end_idx=11,is_malpractice=True)
                    malpractice=True
                else:
                    highlight_keypoints(frame,kp,start_idx=5,end_idx=11,is_malpractice=False)
        if malpractice:
            self.start_detection(frame)
        else:
            self.finish_detection()
        return frame

class PassingPaperDetector(BaseDetector):
    def __init__(self):
        super().__init__("PassingPaper", PASSING_TH, 130)
    def detect(self, kps_list):
        involved=[]
        for i in range(len(kps_list)):
            for j in range(i+1,len(kps_list)):
                w1 = kps_list[i][9:11]; w2=kps_list[j][9:11]
                if np.linalg.norm(w1[0]-w2[1])<80:  # stricter to reduce false positives
                    involved.append((i,j))
        return involved
    def check(self, frame, results):
        kps_list=[]
        for r in results:
            if not getattr(r,"keypoints",None):
                continue
            kps_list.extend(r.keypoints.xy.cpu().numpy())
        involved_pairs=self.detect(kps_list)
        persons_involved=set([i for pair in involved_pairs for i in pair])
        for idx,kp in enumerate(kps_list):
            highlight_keypoints(frame,kp,start_idx=9,end_idx=11,is_malpractice=idx in persons_involved)
            if idx not in persons_involved:  # green for normal
                highlight_keypoints(frame,kp,start_idx=9,end_idx=11,is_malpractice=False)
        if persons_involved:
            self.start_detection(frame)
        else:
            self.finish_detection()
        return frame

# -----------------------
# Main loop
# -----------------------
def main():
    source=CAMERA_INDEX if USE_CAMERA else VIDEO_PATH
    cap=cv2.VideoCapture(int(source) if USE_CAMERA else str(source))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    pose_model = YOLO(POSE_MODEL)
    detectors=[
        LeaningDetector(),
        HandRaiseDetector(),
        PassingPaperDetector()
    ]

    while True:
        ret,frame=cap.read()
        if not ret: break
        frame=cv2.resize(frame,(FRAME_WIDTH,FRAME_HEIGHT))
        frame_rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        pose_results = pose_model(frame_rgb,verbose=False)

        now=datetime.now()
        cv2.putText(frame,f"{now:%d-%m-%Y %H:%M:%S}",(50,30),
                    cv2.FONT_HERSHEY_DUPLEX,1,(255,255,255),2)

        for det in detectors:
            frame=det.check(frame,pose_results)

        cv2.imshow("Exam Monitor",frame)
        if cv2.waitKey(1) & 0xFF==ord('q'):
            break

    for det in detectors:
        det.finish_detection()
    cap.release()
    cv2.destroyAllWindows()
    if cursor: cursor.close()
    if db_connection: db_connection.close()

if __name__=="__main__":
    main()
