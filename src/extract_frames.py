import cv2
import os

def extract_frames(video_root, output_dir, skip=5):
    os.makedirs(output_dir, exist_ok=True)

    for category in ["normal", "risk"]:
        folder = os.path.join(video_root, category)

        for video in os.listdir(folder):
            cap = cv2.VideoCapture(os.path.join(folder, video))
            count = 0
            frame_id = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if count % skip == 0:
                    name = f"{video.split('.')[0]}_{frame_id}.jpg"
                    cv2.imwrite(os.path.join(output_dir, name), frame)
                    frame_id += 1

                count += 1

            cap.release()