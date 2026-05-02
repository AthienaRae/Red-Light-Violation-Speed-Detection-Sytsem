import cv2
import time
from detector import ViolationDetector
from speed_estimator import SpeedEstimator
from utils import save_screenshot

# --- Config ---
VIDEO_SOURCE = r"C:\Users\91701\Downloads\testvideo.mp4"         # 0 = webcam, or put "path/to/video.mp4"
COOLDOWN_SECONDS = 3      # don't save screenshots every single frame

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    detector = ViolationDetector()
    speed_est = SpeedEstimator()

    last_violation_time = 0

    print("Starting detection. Press Q to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Feature 1: red light + vehicle detection
        frame, violation, vehicle_boxes = detector.detect(frame)

        # Feature 2: optical flow speed estimation
        frame, speed_labels = speed_est.estimate(frame, vehicle_boxes)

        # Annotate speed labels on each vehicle box
        for (x1, y1, x2, y2), label in zip(vehicle_boxes, speed_labels):
            cv2.putText(frame, f"Speed: {label}", (x1, y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

        # Violation banner + screenshot
        if violation:
            now = time.time()
            cv2.putText(frame, "!! VIOLATION DETECTED !!", (30, 50),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)
            if now - last_violation_time > COOLDOWN_SECONDS:
                save_screenshot(frame)
                last_violation_time = now

        cv2.imshow("Red Light Violation Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()