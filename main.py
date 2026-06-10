from ultralytics import YOLO
import cv2
import math

# ==========================================
# 1. CAMERA CONFIGURATION SETUP
# ==========================================
# Add your cameras here. Works with USB indexes (0, 1, 2) or CCTV RTSP URLs.
CAMERAS = [
    {
        "source": 1,                      # External USB Camera (or RTSP URL string)
        "name": "Camera 1 - Main Area",
        "roi": [100, 100, 540, 400],      # Default Zone: [X1, Y1, X2, Y2]
        "is_drawing": False,
        "cap": None
    },
    {
        "source": 0,                      # Internal Built-in Camera (or RTSP URL string)
        "name": "Camera 2 - Secondary Area",
        "roi": [50, 50, 450, 350],        # Independent starting zone
        "is_drawing": False,
        "cap": None
    }
]

# Global tracking history to stop flashing/flickering across frames
TRACKED_PERSONS = {0: [], 1: []}
MAX_TRACKING_DISTANCE = 50  # Max pixel movement allowed between frames
SMOOTHING_THRESHOLD = 10    # Minimum continuous frames to confirm status swap

# ==========================================
# 2. ISOLATED MOUSE CALLBACK GENERATOR
# ==========================================
def get_mouse_callback(cam_idx):
    def move_restricted_zone(event, x, y, flags, param):
        cam = CAMERAS[cam_idx]
        if event == cv2.EVENT_LBUTTONDOWN:
            cam["is_drawing"] = True
            cam["roi"][0], cam["roi"][1] = x, y
            cam["roi"][2], cam["roi"][3] = x, y
        elif event == cv2.EVENT_MOUSEMOVE:
            if cam["is_drawing"]:
                cam["roi"][2], cam["roi"][3] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            cam["is_drawing"] = False
            x_min, x_max = min(cam["roi"][0], x), max(cam["roi"][0], x)
            y_min, y_max = min(cam["roi"][1], y), max(cam["roi"][1], y)
            if (x_max - x_min) > 20 and (y_max - y_min) > 20:
                cam["roi"] = [x_min, y_min, x_max, y_max]
    return move_restricted_zone

# ==========================================
# 3. INITIALIZATION
# ==========================================
print("Loading Custom Pro PPE model...")
model = YOLO("models/best.pt") 

active_cameras = []
for idx, cam in enumerate(CAMERAS):
    cap = cv2.VideoCapture(cam["source"])
    if not cap.isOpened():
        print(f"Warning: Could not open source {cam['source']}. Skipping.")
        continue
    cam["cap"] = cap
    cv2.namedWindow(cam["name"])
    cv2.setMouseCallback(cam["name"], get_mouse_callback(idx))
    active_cameras.append(cam)

if not active_cameras:
    print("Error: No cameras could be opened. Exiting.")
    exit()

print("System Operational! Use your mouse to draw or adjust restricted zones live.")

# ==========================================
# 4. MAIN PROCESSING LOOP
# ==========================================
while True:
    for cam_idx, cam in enumerate(active_cameras):
        ret, frame = cam["cap"].read()
        if not ret:
            continue  

        # Normalize boundaries to protect against negative scaling/inverted tracking paths
        rx1, ry1, rx2, ry2 = cam["roi"]
        zx1, zx2 = min(rx1, rx2), max(rx1, rx2)
        zy1, zy2 = min(ry1, ry2), max(ry1, ry2)

        # Render Restricted Zone Indicators
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255, 0, 0), 2)
        cv2.putText(frame, f"{cam['name']} (Restricted Zone)", (zx1, zy1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Run inference using low confidence threshold targeting close-quarters tracking
        results = model(frame, conf=0.4, iou=0.45)
        boxes = results[0].boxes

        persons, hardhats, vests = [], [], []

        for box in boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label in ["Person", "person"]:
                persons.append((x1, y1, x2, y2))
            elif label == "Hardhat":
                hardhats.append((x1, y1, x2, y2))
            elif label == "Safety Vest":
                vests.append((x1, y1, x2, y2))

        current_frame_tracks = []

        # Process isolated personal data 
        for person in persons:
            px1, py1, px2, py2 = person
            pcx, pcy = (px1 + px2) // 2, (py1 + py2) // 2
            person_height = py2 - py1

            # Zone Verification Boundary Filter
            if not (zx1 < pcx < zx2 and zy1 < pcy < zy2):
                continue

            # ---------------- SMART SPATIAL PLACEMENT LOGIC ----------------
            # Helmet condition: must cross bounds AND occupy top 45% of person's total bounding height
            frame_has_helmet = False
            for hx1, hy1, hx2, hy2 in hardhats:
                hcx = (hx1 + hx2) // 2
                hcy = (hy1 + hy2) // 2
                if px1 <= hcx <= px2 and py1 <= hcy <= (py1 + int(person_height * 0.45)):
                    frame_has_helmet = True
                    break

            # Vest condition: must cross bounds AND align below top 20% profile depth
            frame_has_vest = False
            for vx1, vy1, vx2, vy2 in vests:
                vcx = (vx1 + vx2) // 2
                vcy = (vy1 + vy2) // 2
                if px1 <= vcx <= px2 and (py1 + int(person_height * 0.20)) <= vcy <= py2:
                    frame_has_vest = True
                    break

            # ---------------- TEMPORAL EYE-TRACK BUFFER ----------------
            matched_track = None
            min_dist = MAX_TRACKING_DISTANCE
            
            for track in TRACKED_PERSONS[cam_idx]:
                tx, ty = track["center"]
                dist = math.hypot(pcx - tx, pcy - ty)
                if dist < min_dist:
                    min_dist = dist
                    matched_track = track

            if matched_track:
                matched_track["center"] = (pcx, pcy)
                matched_track["frames_since_seen"] = 0
                
                # Increment frame confirmation counter when visible, decrement when hidden
                matched_track["helmet_frames"] = min(SMOOTHING_THRESHOLD, matched_track["helmet_frames"] + 1) if frame_has_helmet else max(0, matched_track["helmet_frames"] - 1)
                matched_track["vest_frames"] = min(SMOOTHING_THRESHOLD, matched_track["vest_frames"] + 1) if frame_has_vest else max(0, matched_track["vest_frames"] - 1)
                current_frame_tracks.append(matched_track)
            else:
                # Intact baseline mapping to ignore frame clipping errors on initial tracking entry
                new_track = {
                    "center": (pcx, pcy),
                    "helmet_frames": SMOOTHING_THRESHOLD if frame_has_helmet else 0,
                    "vest_frames": SMOOTHING_THRESHOLD if frame_has_vest else 0,
                    "frames_since_seen": 0
                }
                current_frame_tracks.append(new_track)
                matched_track = new_track

            # Confirm status states based on history parameters
            has_helmet = matched_track["helmet_frames"] > (SMOOTHING_THRESHOLD // 2)
            has_vest = matched_track["vest_frames"] > (SMOOTHING_THRESHOLD // 2)

            # ---------------- OUTPUT DRAW INTERFACE ----------------
            if has_helmet and has_vest:
                color = (0, 255, 0) # Green 
                text = "SAFE"
            else:
                color = (0, 0, 255) # Red 
                warnings = []
                if not has_helmet: warnings.append("NO HELMET")
                if not has_vest: warnings.append("NO VEST")
                text = ", ".join(warnings)

            cv2.rectangle(frame, (px1, py1), (px2, py2), color, 3)
            cv2.putText(frame, text, (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Drop tracks when entities exit tracking frame bounds
        for track in TRACKED_PERSONS[cam_idx]:
            if track not in current_frame_tracks:
                track["frames_since_seen"] += 1
        
        TRACKED_PERSONS[cam_idx] = [t for t in current_frame_tracks if t["frames_since_seen"] < 15]

        cv2.imshow(cam["name"], frame)

    if cv2.waitKey(1) == 27:
        break

for cam in active_cameras:
    cam["cap"].release()
cv2.destroyAllWindows()