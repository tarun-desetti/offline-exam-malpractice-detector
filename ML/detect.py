# turning_back.py
from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime
import mysql.connector
import shutil
import os
import sys 

# If running as client, use Paramiko + SCP for SSH connection
IS_CLIENT = False  # Change to True if running on the client

if IS_CLIENT:
    import paramiko
    from scp import SCPClient
 
# --- PATH SETUP (FIX for media folder saving) ---
# Get the absolute path of the script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Assuming 'media' is one level up from the script's location (ML)
MEDIA_DIR = os.path.join(SCRIPT_DIR, "..", "media")
# Make it absolute and ensure a trailing separator (optional but helpful)
MEDIA_DIR = os.path.abspath(MEDIA_DIR) + os.sep


# ========================
# CONFIGURABLE VARIABLES
# ========================
USE_CAMERA = False
CAMERA_INDEX = 0
# Use a raw string for Windows paths
VIDEO_PATH = "exam_hall_real (online-video-cutter.com) (1).mp4" 

LECTURE_HALL_NAME = "LH2"
BUILDING = "KE Block"

DB_USER = "proctoring_user"
DB_PASSWORD = "murali"
DB_NAME = "proctoring_db"

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

POSE_MODEL_PATH = "yolov8n-pose.pt"
# MEDIA_DIR is now defined above
# Actions and their respective consecutive frame thresholds
ACTIONS = {
    "Turning Back": 5,  # consecutive frames needed (Kept at 5)
    "Paper Passing": 5  # CHANGED: Lowered to 5 to catch quick interactions
}
# ========================

# ========================
# SSH CONFIG (Only if client)
# ========================
if IS_CLIENT:
    hostname = "172.16.30.203"  # Host system IP
    username = "SHRUTI S"
    password_ssh = "1234shibu"

    try:
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(hostname, port=22, username=username, password=password_ssh)
        scp = SCPClient(ssh.get_transport())
    except Exception as e:
        print(f"SSH Connection Error: {e}")
        sys.exit(1)


    # Remote DB from client
    db = mysql.connector.connect(
        host=hostname,
        port=3306,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )
else:
    # Local DB connection on host
    db = mysql.connector.connect(
        host="localhost",
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )

cursor = db.cursor()

# ========================
# Load YOLOv8 pose model
# ========================
pose_model = YOLO(POSE_MODEL_PATH)

# ========================
# Video source
# ========================
cap = cv2.VideoCapture(CAMERA_INDEX if USE_CAMERA else VIDEO_PATH)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# Keypoint Indices
NOSE_IDX, L_EYE_IDX, R_EYE_IDX, L_EAR_IDX, R_EAR_IDX = 0, 1, 2, 3, 4
L_SHOULDER_IDX, R_SHOULDER_IDX = 5, 6
L_WRIST_IDX, R_WRIST_IDX = 9, 10
MIN_KP_COUNT = 17 

def is_detected(kp):
    """Helper to check if a keypoint is present (x > 0 or y > 0)."""
    return kp is not None and len(kp) >= 2 and (kp[0] > 0 or kp[1] > 0)

def is_turning_back(keypoints):
    """
    Check for turning back. (Uses keypoint indices 0-6: Nose to R-Shoulder)
    """
    if keypoints is None or len(keypoints) < 7:
        return False

    nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder = keypoints[:7]
        
    # 1. Check for basic body visibility
    if not is_detected(left_shoulder) or not is_detected(right_shoulder):
        return False
        
    shoulder_dist = abs(left_shoulder[0] - right_shoulder[0])
    
    if shoulder_dist < 20: 
        return False
    
    # 2. Strongest Indicator: Face Obscurement 
    face_keypoints_present = is_detected(nose) or is_detected(left_eye) or is_detected(right_eye)

    if not face_keypoints_present:
        return True

    # 3. Secondary Check: Severe Foreshortening
    if is_detected(left_eye) and is_detected(right_eye):
        eye_dist = abs(left_eye[0] - right_eye[0])
        
        if eye_dist < 0.15 * shoulder_dist: 
            return True
            
    return False

def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two keypoints."""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2) if is_detected(p1) and is_detected(p2) else float('inf')

def is_facing_forward(keypoints):
    """
    Checks if a person is facing the camera (forward).
    Used as an anti-false-positive filter for paper passing.
    """
    if keypoints is None or len(keypoints) < 7:
        return False

    l_shoulder = keypoints[L_SHOULDER_IDX]
    r_shoulder = keypoints[R_SHOULDER_IDX]
    l_ear = keypoints[L_EAR_IDX]
    r_ear = keypoints[R_EAR_IDX]

    # Rule 1: Both ears detected (strong indicator of a forward-facing head)
    if is_detected(l_ear) and is_detected(r_ear):
        return True 

    # Rule 2: Both shoulders detected and face keypoints (like nose) are present
    face_keypoints_present = is_detected(keypoints[NOSE_IDX]) or is_detected(keypoints[L_EYE_IDX]) or is_detected(keypoints[R_EYE_IDX])
    if is_detected(l_shoulder) and is_detected(r_shoulder) and face_keypoints_present:
        shoulder_dist = calculate_distance(l_shoulder, r_shoulder)
        
        # If the shoulder distance is high, they are likely facing generally towards the camera.
        if shoulder_dist > FRAME_WIDTH * 0.1: 
             return True

    return False

def is_paper_passing(all_keypoints, frame_width, frame_height):
    """
    Detects paper passing by checking hand proximity and orientation.
    """
    if len(all_keypoints) < 2:
        return None 

    # Threshold for proximity (e.g., 5% of frame height)
    PROXIMITY_THRESHOLD = frame_height * 0.05 
    
    for i in range(len(all_keypoints)):
        kp_i = all_keypoints[i]
        
        # Filter: Skip if person is turning back (already covered by other action)
        if is_turning_back(kp_i): 
             continue

        for j in range(i + 1, len(all_keypoints)):
            kp_j = all_keypoints[j]
            
            # Filter: Skip if person is turning back
            if is_turning_back(kp_j):
                 continue

            # NEW Filter relaxation: Only detect if at least one person is NOT facing straight forward.
            # This is a compromise between strictness and catching quick passes.
            is_i_forward = is_facing_forward(kp_i)
            is_j_forward = is_facing_forward(kp_j)
            
            # If both are facing perfectly forward, it's likely a false positive (e.g., leaning hands on the desk)
            if is_i_forward and is_j_forward:
                 continue

            # Get wrist keypoints for person i and j
            wrist_i_left = kp_i[L_WRIST_IDX] if len(kp_i) > L_WRIST_IDX else None
            wrist_i_right = kp_i[R_WRIST_IDX] if len(kp_i) > R_WRIST_IDX else None
            
            wrist_j_left = kp_j[L_WRIST_IDX] if len(kp_j) > L_WRIST_IDX else None
            wrist_j_right = kp_j[R_WRIST_IDX] if len(kp_j) > R_WRIST_IDX else None
            
            # Check all hand-pair combinations for proximity
            
            # 1. i's right hand to j's left hand
            dist1 = calculate_distance(wrist_i_right, wrist_j_left)
            if dist1 < PROXIMITY_THRESHOLD:
                return (kp_i, kp_j, dist1, "R-L") 

            # 2. i's left hand to j's right hand
            dist2 = calculate_distance(wrist_i_left, wrist_j_right)
            if dist2 < PROXIMITY_THRESHOLD:
                return (kp_i, kp_j, dist2, "L-R") 
            
            # 3. i's left hand to j's left hand
            dist3 = calculate_distance(wrist_i_left, wrist_j_left)
            if dist3 < PROXIMITY_THRESHOLD:
                return (kp_i, kp_j, dist3, "L-L") 

            # 4. i's right hand to j's right hand
            dist4 = calculate_distance(wrist_i_right, wrist_j_right)
            if dist4 < PROXIMITY_THRESHOLD:
                return (kp_i, kp_j, dist4, "R-R") 
                
    return None

# Dictionary to track consecutive detections for each action
malpractice_counts = {action: 0 for action in ACTIONS}
# Dictionary to control video recording state for each action
video_controls = {action: 0 for action in ACTIONS}
# Dictionary to store VideoWriter object for each action
video_writers = {action: None for action in ACTIONS}

while cap.isOpened():
    
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    
    # --- Per-frame tracking ---
    detected_actions = {action: False for action in ACTIONS}
    all_keypoints_raw = []

    # --------------------------
    # Overlays for date/time and hall info
    # --------------------------
    now = datetime.now()
    day_str = now.strftime('%a')
    date_str = now.strftime('%d-%m-%Y')
    time_display = now.strftime('%I:%M:%S %p').lower()
    overlay_text = f"{day_str} | {date_str} | {time_display}"
    cv2.putText(frame, overlay_text, (50, 100), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255,255,255), 2, cv2.LINE_AA)

    lecture_hall_text = f"{LECTURE_HALL_NAME} | {BUILDING}"
    cv2.putText(frame, lecture_hall_text, (50, FRAME_HEIGHT - 50),
                 cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    pose_results = pose_model(frame, verbose=False)

    # --------------------------
    # Collect Keypoints and Check 'Turning Back'
    # --------------------------
    for result in pose_results:
        keypoints_raw = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else []
        for kp in keypoints_raw:
             # Store all keypoints for multi-person interaction check
             all_keypoints_raw.append(kp)

             # --- Turning Back Check ---
             if is_turning_back(kp):
                 detected_actions["Turning Back"] = True
                 cv2.putText(frame, "Turning Back!", (850, 100),
                             cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3) # RED
                 
                 # Draw keypoints in RED for detected person
                 for i, (x, y) in enumerate(kp):
                     color = (0, 0, 255) if i < 7 else (0, 255, 0) # Face/Shoulders in Red
                     cv2.circle(frame, (int(x), int(y)), 5, color, -1)
             else:
                 # Draw keypoints in GREEN for normal/unflagged posture
                 for x, y in kp:
                     cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)

    # --------------------------
    # Paper Passing Check (Requires multi-person)
    # --------------------------
    paper_passing_result = is_paper_passing(all_keypoints_raw, FRAME_WIDTH, FRAME_HEIGHT)
    
    if paper_passing_result is not None:
        detected_actions["Paper Passing"] = True
        
        # Highlight hands in BLUE (255, 0, 0 in BGR)
        BLUE_COLOR = (255, 0, 0) 
        
        kp1, kp2, dist, hand_pair = paper_passing_result
        wrist_indices = [L_WRIST_IDX, R_WRIST_IDX] 
        
        # Highlight the keypoints involved in the proximity detection
        for kp in [kp1, kp2]:
            for i in wrist_indices:
                if len(kp) > i and is_detected(kp[i]):
                    cv2.circle(frame, (int(kp[i][0]), int(kp[i][1])), 8, BLUE_COLOR, -1) 

        # Overlay text
        cv2.putText(frame, "Paper Passing!", (850, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, BLUE_COLOR, 3) 
        cv2.putText(frame, f"Hand Dist: {dist:.2f}", (850, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLUE_COLOR, 1)

    # --------------------------
    # Malpractice and Recording Logic (Updated for instant save on threshold)
    # --------------------------
    for action, threshold in ACTIONS.items():
        ACTION_NAME = action
        LOCAL_TEMP_VIDEO = f"output_{action.replace(' ', '').lower()}.mp4"

        if detected_actions[action]:
            
            # If recording hasn't started, start it
            if video_controls[action] == 0:
                video_controls[action] = 1
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writers[action] = cv2.VideoWriter(LOCAL_TEMP_VIDEO, fourcc, 30, (FRAME_WIDTH, FRAME_HEIGHT))

            malpractice_counts[action] += 1
            
            # Write frame if recording
            if video_writers[action] is not None:
                video_writers[action].write(frame)

            # Check for instant save (CRITICAL FIX for quick actions)
            if malpractice_counts[action] >= threshold and video_controls[action] == 1:
                
                # --- Finalize recording ---
                if video_writers[action] is not None:
                    video_writers[action].release()
                    del video_writers[action] 
                    video_writers[action] = None

                # --- DB & File Saving Logic ---
                now_save = datetime.now()
                date_db = now_save.date().isoformat()
                time_db = now_save.time().strftime('%H:%M:%S')

                # Lecture Hall ID lookup
                cursor.execute(
                    "SELECT id FROM app_lecturehall WHERE hall_name = %s AND building = %s LIMIT 1",
                    (LECTURE_HALL_NAME, BUILDING)
                )
                hall_result = cursor.fetchone()
                hall_id = hall_result[0] if hall_result else None

                # --- FILENAME SETUP ---
                timestamp = now_save.strftime("%Y-%m-%d_%H-%M-%S")
                safe_action_name = ACTION_NAME.replace(" ", "_")
                proof_filename = f"{safe_action_name}_{timestamp}.mp4" 
                
                local_temp = LOCAL_TEMP_VIDEO
                dest_path = os.path.join(MEDIA_DIR, proof_filename)
                
                # FILE SAVING: Ensure MEDIA_DIR exists and copy file
                if not os.path.exists(MEDIA_DIR):
                    os.makedirs(MEDIA_DIR)
                    
                if os.path.exists(local_temp):
                    shutil.copy(local_temp, dest_path)

                    if IS_CLIENT:
                        remote_dest = f"./Documents/Repos/DetectSus/application/application/media/{proof_filename}" 
                        scp.put(local_temp, remote_dest)
                    
                    os.remove(local_temp)

                # DB Insertion
                sql = """
                    INSERT INTO app_malpraticedetection (date, time, malpractice, proof, lecture_hall_id, verified)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """
                values = (date_db, time_db, ACTION_NAME, proof_filename, hall_id, 0)
                cursor.execute(sql, values)
                db.commit()

                # Reset counters/controls
                malpractice_counts[action] = 0
                video_controls[action] = 0
            
        else:
            # Action NOT detected in this frame. Check if a short recording needs cleanup.
            
            # If the count is above 0 but below the threshold, it means the action stopped too soon.
            if 0 < malpractice_counts[action] < threshold:
                if video_controls[action] == 1:
                    # Cleanup failed attempt
                    if video_writers[action] is not None:
                        video_writers[action].release()
                        del video_writers[action] 
                        video_writers[action] = None 
                    
                    if os.path.exists(LOCAL_TEMP_VIDEO):
                        try:
                            os.remove(LOCAL_TEMP_VIDEO)
                        except PermissionError:
                            print(f"Warning: Could not remove temporary file {LOCAL_TEMP_VIDEO}. It may still be locked.")

                    # Reset controls
                    malpractice_counts[action] = 0
                    video_controls[action] = 0

    cv2.imshow("Exam Monitoring", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup on exit
cap.release()

# Final cleanup of the video writers and temporary files
for action in ACTIONS:
    LOCAL_TEMP_VIDEO = f"output_{action.replace(' ', '').lower()}.mp4"
    if video_controls[action] == 1:
        if video_writers[action] is not None:
            video_writers[action].release()
            del video_writers[action] 
            
    if os.path.exists(LOCAL_TEMP_VIDEO):
        try:
            os.remove(LOCAL_TEMP_VIDEO)
        except PermissionError:
            print(f"Warning: Could not remove temporary file {LOCAL_TEMP_VIDEO} on exit. Please delete it manually.")
        
if IS_CLIENT:
    scp.close()
    ssh.close()
    
# Close DB connection
if db.is_connected():
    db.close()
    
cv2.destroyAllWindows()