# eagle_engine_v1.py
# ====================================================================================
# 
# Outputs include boxed jpg images (motion detected) and log.  
# Every frame converted to jpg from input video regardless of object detected. 
#
# Optional output video can be created from the jpg images (toggle bottom of code)


#   This module req's 4 suppor modules in: /supportModules: 
#  - flap_classifier.py
#  - frame_structurer.py
#  - motion_evaluator.py
#  - motion_utils.py
# 
# Eagle Engine V1 – Primary motion and flap detection engine for eagle flights.
# Performs bounding box generation, motion classification, and snapshot logging.
# Now refactored to use centralized path utilities (std_paths.py) and supportModules.

# ➕ NEW: Detect mirrored bounding boxes (e.g., reflection in water)
#         - Calculates ΔY between top/bottom boxes when 2 exist
#         - Removes reflection box from bboxes if detected
#         - Logs delta_y to console for altitude extrapolation

# ====================================================================================

# === EARLY BOOTSTRAP ENVIRONMENT ===
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # Add EagleDetection to sys.path

from std_paths import add_support_module_path, get_paths
add_support_module_path()  # Register supportModules folder for importing helpers

# === CORE IMPORTS ===

import os
import cv2
import csv
import json
import shutil
import matplotlib.pyplot as plt
from pathlib import Path
from statistics import mean

# === Eagle Engine Support Modules ===
from motion_utils import get_motion_contours, filter_contours
from motion_evaluator import evaluate_motion
from flap_classifier import classify_motion
from frame_structurer import create_frame_snapshot
from std_paths import get_paths

# === CONFIGURATION TOGGLES ===
SOURCE_VIDEO = r"C:\AxisRecordings\Object_files\Eagles\Unseen_video\0801-16.mkv"
# SOURCE_VIDEO = r"C:\AxisRecordings\EagleDetection\shortLong_clips\merged_clips\eagleclip_0001.mkv"


MIN_AREA = 1000
Y_RANGE = (400, 1000)
FLAP_SCORE_MIN = 1.0
MOTION_HISTORY_FRAMES = 4
SHOW_PREVIEW = False


# False toggle will save every frame into a jpg image, 
# ✅ True - will only save those frames with motion detections w/ new bounding boxes
SAVE_ONLY_MOTION_FRAMES = True   


# === PATHS & FOLDERS ===
paths = get_paths(SOURCE_VIDEO, module_name="eagleEngine_v1") # set name of output folder
VIDEO_PATH = paths["VIDEO_PATH"]
IMAGE_DIR = paths["IMAGE_DIR"]
VIDEO_DIR = paths["VIDEO_DIR"]
LOG_DIR   = paths["LOG_DIR"]

motion_log_path = LOG_DIR / "motion_log.csv"
telem_json_path = LOG_DIR / "eagle_telemetry_log.json"

# === ENVIRONMENT PREP ===
if IMAGE_DIR.exists():
    shutil.rmtree(IMAGE_DIR)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
ret, prev_frame = cap.read()
if not ret:
    raise RuntimeError("🚫 Failed to read first frame.")

prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
frame_index = 0
motion_log = []
motion_snapshot_log = []
motion_logs = []
motion_history = []
last_box = None

# === MAIN LOOP ===
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # === Detect Motion ===
    contours = get_motion_contours(prev_gray, gray, debug=True)
    filtered = filter_contours(contours, MIN_AREA, debug=True)
    bboxes = [item['bbox'] for item in filtered]
    # mod for using this module w/ 60 frame clips (reflection from water issue)
    
    # Not used -- filters based on shape.
    # filtered = [bbox for bbox in bboxes if 0.5 < (bbox[2]/bbox[3]) < 2.0]

    # =====     Optional aspect ratio filter  ==========
    # filter based on scale overlay (everything above y=700 is valid eagle territory, 
    #  and everything below y=700 is water reflection:)
    bboxes = [bbox for bbox in bboxes if bbox[1] < 725]





    
    # mod for using module w/ 60 frame clips
    print(f"📦 Frame {frame_index}: bboxes = {bboxes}")

    

    motion_result = {
        "bounding_boxes": bboxes,
        "motion_score": round(len(bboxes) / max(1, len(contours)), 2),
        "valid": len(bboxes) > 0
    }

    # === Append motion area to history ===
    motion_area = sum([w * h for (x, y, w, h) in bboxes])
    motion_history.append(motion_area)
    if len(motion_history) > MOTION_HISTORY_FRAMES:
        motion_history.pop(0)

    # === Evaluate Motion and Classify ===
    dx, dy, speed = evaluate_motion(bboxes[0], last_box) if bboxes else (0, 0, 0)
    last_box = bboxes[0] if bboxes else None

    flap_result = classify_motion(motion_history, FLAP_SCORE_MIN)




    # === Create Snapshot ===
    regions = [{
        "bbox": bbox,
        "dx": dx,
        "dy": dy,
        "speed": speed,
        "motion_type": flap_result[0],
        "flap_score": flap_result[1],
        "flight_mode": flap_result[2],
        "confidence": flap_result[3]
    } for bbox in bboxes]

    if not SAVE_ONLY_MOTION_FRAMES or len(bboxes) > 0:
        snapshot = create_frame_snapshot(frame_index, fps, regions)
        motion_logs.append(snapshot)

        frame_name = f"frame_{frame_index:04d}.jpg"
        
        # === Draw bounding boxes  ===
        # cv2.imwrite(str(IMAGE_DIR / frame_name), frame)    # mod for using w/ 60 frame clips
        for (x, y, w, h) in bboxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
        # === optional : Y scale overlay                
        for y_pos in range(0, frame.shape[0], 50):  # Every 50px
            cv2.line(frame, (0, y_pos), (15, y_pos), (0, 255, 0), 1)
            cv2.putText(frame, f"{y_pos}", (20, y_pos + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        cv2.imwrite(str(IMAGE_DIR / frame_name), frame)
        
   
        if SHOW_PREVIEW:
            cv2.imshow("Preview", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

        prev_gray = gray
        frame_index += 1
     
        

# -------------------------------------------------------------------------------------------

# === Eval for reflected boundary boxes - remove if applic
# ==== REFLECTION FILTER: REMOVE MIRRORED PAIRS ====
def is_mirrored_pair(box1, box2, max_y_gap=50, max_x_shift=10, max_size_diff=0.4):
    """Heuristic test to detect reflection pairs."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Vertical mirror pattern: box1 above, box2 below (or vice versa)
    y_gap = abs(y2 - y1)
    x_gap = abs(x2 - x1)
    w_ratio = abs(w1 - w2) / max(w1, w2)
    h_ratio = abs(h1 - h2) / max(h1, h2)

    return (
        y_gap <= max_y_gap and
        x_gap <= max_x_shift and
        w_ratio <= max_size_diff and
        h_ratio <= max_size_diff
    )

# === Reflection cleanup ===
def remove_mirror_reflections(boxes):
    removed = set()
    for i in range(len(boxes)):
        if i in removed:
            continue
        for j in range(i + 1, len(boxes)):
            if j in removed:
                continue
            if is_mirrored_pair(boxes[i], boxes[j]):
                # Remove the lower box (larger y)
                lower_idx = i if boxes[i][1] > boxes[j][1] else j
                removed.add(lower_idx)
    return [box for idx, box in enumerate(boxes) if idx not in removed]

# Run reflection filter
bboxes = [item['bbox'] for item in filtered]
bboxes = remove_mirror_reflections(bboxes)

# -----------------------------------------------------------------------------------------------------
   
   

cap.release()
cv2.destroyAllWindows()

# === EXPORT LOGS ===
print(f"✅ Saved {len(motion_logs)} frames with motion annotations")
print(f"🗭 Motion snapshot log: {len(motion_logs)} frames collected")

with open(motion_log_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "bbox_count", "motion_score"])
    for i, snap in enumerate(motion_logs):
        writer.writerow([snap["frame_index"], len(snap["motion_regions"]), snap["motion_regions"][0].get("motion_score", 0.0) if snap["motion_regions"] else 0])

with open(telem_json_path, 'w') as f:
    json.dump(motion_logs, f, indent=2)

print(f"📄 Motion log exported to: {motion_log_path.name}")
print(f"📈 Telemetry log exported to: {telem_json_path.name}")


# === Enhanced Code Features   ( output video and chart ===
# Optional chart + video generator logic (disabled by default, uncomment to enable)
"""
# === Plot Flap Score + Confidence Over Time ===
frames = [entry["frame"] for entry in motion_snapshot_log]
flap_scores = [entry["flap_score"] for entry in motion_snapshot_log]
confidences = [entry["confidence"] for entry in motion_snapshot_log]

if frames:
    plt.figure(figsize=(12, 6))
    plt.plot(frames, flap_scores, label="Flap Score", color="blue", marker="o")
    plt.plot(frames, confidences, label="Confidence", color="green", linestyle="--", marker="x")
    plt.xlabel("Frame")
    plt.ylabel("Score")
    plt.title("Flap Score & Confidence Over Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    chart_path = LOG_DIR / "flap_score_plot.png"
    plt.savefig(chart_path)
    plt.close()
    os.startfile(str(chart_path))

# === Create Annotated Video ===
def create_video_from_frames(frame_dir, output_path, fps=30):
    frame_files = sorted(Path(frame_dir).glob("frame_*.jpg"))
    if not frame_files:
        print("❌ No frames found for video creation.")
        return None

    first_frame = cv2.imread(str(frame_files[0]))
    height, width, _ = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    for frame_file in frame_files:
        frame = cv2.imread(str(frame_file))
        out.write(frame)

    out.release()
    print(f"🎞️ Annotated video saved to: {output_path}")
    return output_path

video_path = create_video_from_frames(SAVE_DIR, LOG_DIR / "eagle_annotated_video.mp4", fps=int(fps))
if video_path and video_path.exists():
    view_video = input("📽️ View the annotated video now? (y/n): ").strip().lower()
    if view_video == 'y':
        os.startfile(str(video_path))

# === Optional: View Individual JPGs ===
while True:
    user_input = input("🔎 Enter frame number to open JPG (or 'q' to quit): ")
    if user_input.lower() == 'q':
        break
    try:
        fnum = int(user_input)
        image_path = Path(SAVE_DIR) / f"frame_{fnum:03d}.jpg"
        if image_path.exists():
            os.startfile(str(image_path))
        else:
            print(f"❌ Frame {fnum} not found in saved images.")
    except ValueError:
        print("⚠️ Invalid input. Please enter a numeric frame number or 'q'.")
"""
