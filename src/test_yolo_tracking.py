from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.track(
    source="D:\smart-surveillance-system\datasets\MOT17_video\MOT17-02-SDP-raw.webm",
    show=True,
    persist=True
)