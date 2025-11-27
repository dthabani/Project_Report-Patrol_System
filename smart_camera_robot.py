import os
import cv2
import time
import torch
import numpy as np
from datetime import datetime
from flask import Flask, Response, render_template, jsonify
from flask_cors import CORS
from jetbot.robot import Robot

import torch.backends.cudnn as cudnn

# FLASK APP
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing for all routes

# CAMERA / DISPLAY CONFIG
dispW = 640
dispH = 480
flip = 4

# GStreamer pipeline string for camera capture
camSet = (
    'nvarguscamerasrc ! video/x-raw(memory:NVMM), width=1280, height=720, '
    'format=NV12, framerate=30/1 ! nvvidconv flip-method=' + str(flip) +
    ' ! video/x-raw, width=' + str(dispW) + ', height=' + str(dispH) +
    ' , format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink'
)

# YOLO CONFIG
YOLO_REPO = "/home/nano/yolov5"
YOLO_MODEL_NAME = "yolov5n"
YOLO_IMG_SIZE = 320          
YOLO_CONF_THRESH = 0.4
YOLO_IOU_THRESH = 0.45

# MOTION DETECTION CONFIG
MIN_MOTION_AREA = 800
MOTION_DILATE_KERNEL = (5, 5)
MOTION_LEARNING_RATE = 0.01

YOLO_FRAME_INTERVAL = 3

# EVENT LOGGING CONFIG
EVENT_DIR = "events"
EVENT_LOG_FILE = os.path.join(EVENT_DIR, "events_log.csv")
PERSON_CLASS_NAME = "person"
PERSON_CONF_LOG_THRESH = 0.6
PERSON_LOG_COOLDOWN_SEC = 5

# ROBOT / AVOIDANCE CONFIG
INVERT_LEFT_MOTOR = True
INVERT_RIGHT_MOTOR = False

ROBOT_FORWARD_SPEED = 0.50
PIVOT_SPEED = 0.70

AVOID_STOP_TIME = 0.5
AVOID_TURN_TIME = 0.9        
AVOID_CLEAR_TIME = 2.0       

ROBOT_CENTER_X = dispW // 2

ROBOT_MIN_OBSTACLE_AREA = 4000
ROBOT_PROXIMITY_Y_THRESHOLD = 380

cooldown_until = 0.0

# SETUP DIRECTORIES & CAMERA
os.makedirs(EVENT_DIR, exist_ok=True)
if not os.path.exists(EVENT_LOG_FILE):
    with open(EVENT_LOG_FILE, "w") as f:
        f.write("timestamp,label,confidence,x1,y1,x2,y2,filename\n")  # Initialize event log CSV with headers

cam = cv2.VideoCapture(camSet)
if not cam.isOpened():
    print("Error: Unable to open camera.")
    exit()

# Warm up camera and stabilize pipeline
print("Warming up camera and stabilizing GStreamer pipeline...")
for i in range(10):
    ret, frame = cam.read()
    if ret:
        print(f"Warmup frame {i+1} read.")
    else:
        print(f"Warning: Failed to read warmup frame {i+1}.")
        break
time.sleep(0.2)
print("Camera initialization complete.")

# Additional camera warmup to ensure stable frames
print("Warming up camera...")
for i in range(10):
    ret, frame = cam.read()
    if not ret:
        print(f"Warning: failed to read warmup frame {i+1}")
        break
    time.sleep(0.05)
print("Camera warmup done.")

# Background subtractor for motion detection
backSub = cv2.createBackgroundSubtractorMOG2(
    history=300,
    varThreshold=16,
    detectShadows=True
)

# YOLO MODEL INIT
print("Loading YOLOv5 model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
cudnn.benchmark = True

# Load YOLOv5 model locally
model = torch.hub.load(YOLO_REPO, YOLO_MODEL_NAME, source='local', pretrained=True)
model.to(device)
model.eval()
class_names = model.names
print("YOLOv5 loaded on device:", device)

frame_count = 0
last_yolo_results = []
last_person_log_time = 0.0

robot = Robot()

# HELPER FUNCTIONS
def apply_motor_polarity(left_speed, right_speed):
    # Adjust motor speeds based on inversion configuration
    if INVERT_LEFT_MOTOR:
        left_speed = -left_speed
    if INVERT_RIGHT_MOTOR:
        right_speed = -right_speed
    return left_speed, right_speed


def drive(left_dir, right_dir, speed):
    """
    left_dir/right_dir ∈ {-1, 0, +1}
    Returns motor speeds with polarity applied.
    """
    return apply_motor_polarity(left_dir * speed, right_dir * speed)


def detect_motion_boxes(frame_gray):
    # Apply background subtraction and morphological operations to detect motion areas
    fgmask = backSub.apply(frame_gray, learningRate=MOTION_LEARNING_RATE)

    _, thresh = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MOTION_DILATE_KERNEL)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.dilate(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_MOTION_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        motion_boxes.append((x, y, w, h))

    return motion_boxes


def run_yolo(frame_bgr):
    """
    Run YOLOv5 on a BGR frame and return detections:
    list of dicts: [{'label': str, 'conf': float, 'bbox': (x1,y1,x2,y2)}, ...]
    """
    # Enhance image contrast and brightness before detection
    frame_bgr = cv2.convertScaleAbs(frame_bgr, alpha=1.2, beta=15)

    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    img_small = cv2.resize(img_rgb, (YOLO_IMG_SIZE, YOLO_IMG_SIZE))
    results = model(img_small)

    det = results.xyxy[0].detach().cpu().numpy()

    detections = []
    scale_x = dispW / YOLO_IMG_SIZE
    scale_y = dispH / YOLO_IMG_SIZE

    for *xyxy, conf, cls_id in det:
        if conf < YOLO_CONF_THRESH:
            continue
        x1, y1, x2, y2 = xyxy
        x1 = int(x1 * scale_x)
        x2 = int(x2 * scale_x)
        y1 = int(y1 * scale_y)
        y2 = int(y2 * scale_y)
        label = class_names[int(cls_id)]
        detections.append({
            "label": label,
            "conf": float(conf),
            "bbox": (x1, y1, x2, y2)
        })
    return detections


def bbox_center(bbox):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return cx, cy


def bbox_intersects_motion(bbox, motion_boxes):
    # Check if bounding box center overlaps any motion detection box
    cx, cy = bbox_center(bbox)
    for (mx, my, mw, mh) in motion_boxes:
        if mx <= cx <= mx + mw and my <= cy <= my + mh:
            return True
    return False


def log_person_event(frame, det):
    global last_person_log_time

    now = time.time()
    # Enforce cooldown between logging events to avoid duplicates
    if now - last_person_log_time < PERSON_CONF_LOG_THRESH:
        return

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    label = det["label"]
    conf = det["conf"]
    x1, y1, x2, y2 = det["bbox"]

    filename_placeholder = "N/A"

    # Append detection event to CSV log file
    with open(EVENT_LOG_FILE, "a") as f:
        line = f"{ts},{label},{conf:.3f},{x1},{y1},{x2},{y2},{filename_placeholder}\n"
        f.write(line)

    print(f"[EVENT] {label} detected at {ts} with {conf*100:.1f}% confidence")
    last_person_log_time = now


def evaluate_yolo_obstacles(yolo_dets):
    """
    Returns:
        should_avoid (bool)
        direction ('left' or 'right') - direction to ESCAPE TOWARD
    We sum how much of each side of the image is blocked and escape
    toward the side with less blockage.
    """
    left_block = 0
    right_block = 0

    for det in yolo_dets:
        x1, y1, x2, y2 = det["bbox"]

        if y2 < ROBOT_PROXIMITY_Y_THRESHOLD:
            continue

        area = (x2 - x1) * (y2 - y1)
        if area < ROBOT_MIN_OBSTACLE_AREA:
            continue

        center_x = (x1 + x2) / 2

        if center_x < ROBOT_CENTER_X:
            left_block += area
        else:
            right_block += area

    if left_block == 0 and right_block == 0:
        return False, None

    if left_block > right_block:
        return True, "right"  # Obstacle more on left, escape right
    else:
        return True, "left"   # Obstacle more on right, escape left


def execute_avoidance(robot, direction):
    global cooldown_until

    print("\n=== AVOIDANCE START ===")

    robot.stop()
    time.sleep(AVOID_STOP_TIME)

    if direction == "right":
        print("Obstacle on LEFT side → escape to the RIGHT")
        fl, fr = drive(+1, -1, PIVOT_SPEED)  # Turn RIGHT in place
    else:
        print("Obstacle on RIGHT side → escape to the LEFT")
        fl, fr = drive(-1, +1, PIVOT_SPEED)  # Turn LEFT in place

    robot.set_motors(fl, fr)
    time.sleep(AVOID_TURN_TIME)
    robot.stop()

    print("Moving forward along bypass path...")
    fwd_l, fwd_r = drive(+1, +1, ROBOT_FORWARD_SPEED)  # Move forward
    robot.set_motors(fwd_l, fwd_r)
    time.sleep(AVOID_CLEAR_TIME)
    robot.stop()

    print("Turning back to direction parallel to original path...")
    robot.set_motors(-fl, -fr)  # Turn back opposite direction to realign
    time.sleep(AVOID_TURN_TIME)
    robot.stop()

    cooldown_until = time.time() + 1.5  # Set cooldown to prevent immediate repeated avoidance
    print("=== AVOIDANCE COMPLETE ===\n")

# VIDEO STREAM + ROBOT LOOP
def gen_frames():
    global frame_count, last_yolo_results, cooldown_until

    while True:
        ret, frame = cam.read()
        if not ret:
            print("Error: Failed to grab frame")
            break

        frame_count += 1

        # Overlay camera info and timestamp on frame
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, "B-Max Camera 01", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, timestamp_str, (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "REC", (dispW - 110, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.circle(frame, (dispW - 40, 23), 8, (0, 0, 255), -1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion_boxes = detect_motion_boxes(gray)

        # Run YOLO detection every N frames or if no previous results
        if frame_count % YOLO_FRAME_INTERVAL == 0 or len(last_yolo_results) == 0:
            last_yolo_results = run_yolo(frame)

        dets = last_yolo_results

        now = time.time()

        if now < cooldown_until:
            # Continue moving forward during avoidance cooldown
            f_l, f_r = drive(+1, +1, ROBOT_FORWARD_SPEED)
            robot.set_motors(f_l, f_r)
        else:
            should_avoid, direction = evaluate_yolo_obstacles(dets)
            if should_avoid:
                execute_avoidance(robot, direction)
            else:
                # Move forward normally if no obstacles
                f_l, f_r = drive(+1, +1, ROBOT_FORWARD_SPEED)
                robot.set_motors(f_l, f_r)

        # Draw motion detection boxes
        for (mx, my, mw, mh) in motion_boxes:
            cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (255, 0, 0), 2)

        # Draw detection boxes and labels
        for det in dets:
            bbox = det["bbox"]
            label = det["label"]
            conf = det["conf"]

            moving = bbox_intersects_motion(bbox, motion_boxes)

            x1, y1, x2, y2 = bbox
            color = (0, 255, 0) if moving else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            text = f"{label} {conf*100:.1f}%"
            cv2.putText(frame, text, (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            # Log person detection events if motion detected and confidence high
            if moving and label.lower() == PERSON_CLASS_NAME and conf >= PERSON_CONF_LOG_THRESH:
                log_person_event(frame, det)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            print("Error: Failed to encode frame")
            break

        jpg_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpg_bytes + b'\r\n\r\n')

# FLASK ROUTES
@app.route('/')
def index():
    return render_template(
        'index.html',
        event_logs=[],
        location="B-Max Warehouse <JETSON_NANO_IP_ADDRESS>"  # Replace with actual IP
    )


@app.route('/get_logs')
def get_logs():
    event_logs = []

    try:
        if not os.path.exists(EVENT_LOG_FILE):
            return jsonify({"logs": []})

        with open(EVENT_LOG_FILE, 'r') as f:
            logs = f.readlines()
    except Exception as e:
        print(f"Error reading log file: {e}")
        return jsonify({"logs": []})

    if len(logs) > 1:
        logs = logs[1:]
        logs = logs[-15:] # Get last 15 logs
    else:
        logs = []

    for log in logs:
        log_data = log.strip().split(',')
        if len(log_data) < 8:
            continue

        try:
            location_str = f"({log_data[3]}, {log_data[4]})"
            confidence_val = log_data[2].strip()

            event_logs.append({
                "timestamp": log_data[0],
                "label": log_data[1],
                "confidence": float(confidence_val),
                "location": location_str
            })
        except ValueError as e:
            print(f"Skipping bad log line due to conversion error: {e}, Data: {log}")
            continue

    event_logs.reverse() 
    return jsonify({"logs": event_logs})


@app.route('/video_feed')
def video_feed():
    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# MAIN ENTRY POINT
if __name__ == '__main__':
    try:
        app.run(host='0.0.0.0', port=5000, debug=False)
    finally:
        robot.stop()
        cam.release()