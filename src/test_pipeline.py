import cv2
import os
from detect_and_classify import process_frame


def test_videos(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    videos = os.listdir(input_folder)

    if len(videos) == 0:
        print("❌ No videos found")
        return

    result_file = open("outputs/results.txt", "w", encoding="utf-8")

    for video in videos:
        video_path = os.path.join(input_folder, video)

        print("\n==============================")
        print(f"Processing: {video}")
        print("==============================")

        cap = cv2.VideoCapture(video_path)

        width = int(cap.get(3))
        height = int(cap.get(4))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        out = cv2.VideoWriter(
            os.path.join(output_folder, "out_" + video),
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height)
        )

        risk_count = 0
        normal_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = process_frame(frame)

            for (x1, y1, x2, y2), label, count in results:

                if label == "RISK":
                    risk_count += 1
                    color = (0, 0, 255)
                else:
                    normal_count += 1
                    color = (0, 255, 0)

                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label text
                cv2.putText(frame,
                            f"{label} ({count})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2)

            # SAVE VIDEO ONLY (NO DISPLAY)
            out.write(frame)

        cap.release()
        out.release()

        # FINAL RESULT
        final = "RISK VIDEO" if risk_count > normal_count else "NORMAL VIDEO"

        # PRINT IN TERMINAL
        print(f"Status: {final}\n")

        # SAVE TO FILE
        result_file.write(f"{video} -> {final}\n")

    result_file.close()
    print("✅ Testing Completed!")


if __name__ == "__main__":
    test_videos("test_videos", "outputs/annotated_videos")