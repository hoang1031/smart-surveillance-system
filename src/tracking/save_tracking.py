import json
import cv2
from ultralytics import YOLO

# ==========================
# Config
# ==========================


VIDEO_PATH = r"D:\smart-surveillance-system\datasets\MOT17_video\MOT17-02-SDP-raw.webm"
MODEL_PATH = "yolo11n.pt"
OUTPUT_JSON = "tracking.json"

CONF_THRESHOLD = 0.4


# ==========================
# Load model
# ==========================

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"FPS: {fps}")


# ==========================
# Processing & Tracking
# ==========================

tracking_data = []  # Initialize an empty list to hold all tracking data
frame_id = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_id += 1
    timestamp = frame_id / fps

    results = model.track(
        frame,
        persist=True,
        conf=CONF_THRESHOLD,
        verbose=False
    )

    result = results[0]

    if result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        for box, track_id, cls, conf in zip(boxes, ids, classes, confidences):
            x1, y1, x2, y2 = box
            class_name = model.names[int(cls)]

            # Pack data into a dictionary (JSON object)
            record = {
                "frame_id": frame_id,
                "timestamp_sec": round(timestamp, 2),
                "track_id": int(track_id),
                "class": class_name,
                "confidence": round(float(conf), 3),
                "bbox": {
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2)
                }
            }
            tracking_data.append(record)

    print(f"Processed frame {frame_id}", end="\r")

cap.release()
print("\nProcessing complete. Writing to JSON...")


# ==========================
# Save to JSON file
# ==========================

with open(OUTPUT_JSON, mode="w", encoding="utf-8") as file:
    # indent=4 enables pretty-printing for better readability
    json.dump(tracking_data, file, indent=4, ensure_ascii=False)

print("Done.")
print(f"Saved: {OUTPUT_JSON}")