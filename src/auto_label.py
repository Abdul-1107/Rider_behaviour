from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

def auto_label(image_dir, label_dir):
    os.makedirs(label_dir, exist_ok=True)

    for img in os.listdir(image_dir):
        path = os.path.join(image_dir, img)
        frame = cv2.imread(path)

        results = model(frame)[0]
        h, w, _ = frame.shape

        label_path = os.path.join(label_dir, img.replace(".jpg", ".txt"))

        with open(label_path, "w") as f:
            for box in results.boxes:
                cls = int(box.cls[0])

                # keep only person & motorcycle
                if cls not in [0, 3]:
                    continue

                x1, y1, x2, y2 = box.xyxy[0]

                xc = ((x1 + x2) / 2) / w
                yc = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                # remap classes
                cls = 0 if cls == 0 else 1

                f.write(f"{cls} {xc} {yc} {bw} {bh}\n")