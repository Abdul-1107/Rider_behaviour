from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")

    model.train(
        data="config/data.yaml",
        epochs=35,
        imgsz=416,      # 🔻 reduce image size
        batch=4,        # 🔻 reduce batch size
        workers=0,      # 🔻 VERY IMPORTANT (fix Windows error)
        device=0,       # use GPU
        name="rider_model"
    )

if __name__ == "__main__":
    train()