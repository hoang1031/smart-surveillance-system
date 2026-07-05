from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.track(
    source=r"D:\smart-surveillance-system\datasets\MOT17_video\MOT17-02-SDP-raw.webm",
    conf=0.4,
    persist=True,
    show=True,

)
print(results)