from ultralytics import YOLO

model = YOLO("models/best.pt")

def process_frame(frame):
    results = model(frame)[0]

    persons = []
    bikes = []

    for box in results.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if cls == 0:
            persons.append([x1,y1,x2,y2])
        elif cls == 1:
            bikes.append([x1,y1,x2,y2])

    final = []

    for bike in bikes:
        count = 0
        bx1,by1,bx2,by2 = bike

        for p in persons:
            px1,py1,px2,py2 = p
            cx = (px1+px2)//2
            cy = (py1+py2)//2

            if bx1 < cx < bx2 and by1 < cy < by2:
                count += 1

        label = "RISK" if count >= 2 else "NORMAL"

        final.append((bike, label, count))

    return final