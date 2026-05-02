from ultralytics import YOLO
import cv2

# COCO class IDs we care about
TRAFFIC_LIGHT_ID = 9
CAR_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck

class ViolationDetector:
    def __init__(self):
        self.model = YOLO("yolov8n.pt")  # downloads automatically first run

    def detect(self, frame):
        results = self.model(frame, verbose=False)[0]
        boxes = results.boxes

        red_light_active = False
        moving_vehicles = []

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls_id == TRAFFIC_LIGHT_ID and conf > 0.4:
                # Crop the light and check dominant color
                light_crop = frame[y1:y2, x1:x2]
                if self._is_red(light_crop):
                    red_light_active = True
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, "RED LIGHT", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            elif cls_id in CAR_IDS and conf > 0.4:
                moving_vehicles.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)

        violation = red_light_active and len(moving_vehicles) > 0
        return frame, violation, moving_vehicles

    def _is_red(self, crop):
        """Check if the top portion of a traffic light crop is red."""
        if crop.size == 0:
            return False
        h = crop.shape[0]
        top = crop[:h // 3, :]  # top third = red lamp position
        hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        import numpy as np
        # Red hue wraps around 0/180 in HSV
        mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
        red_pixels = cv2.countNonZero(mask1) + cv2.countNonZero(mask2)
        total_pixels = top.shape[0] * top.shape[1]
        return red_pixels / (total_pixels + 1e-5) > 0.15