import cv2
import numpy as np

class SpeedEstimator:
    """
    Uses Lucas-Kanade sparse optical flow to estimate relative vehicle speed.
    Returns a qualitative label: Slow / Medium / Fast.
    This is a classical ML/CV algorithm — no neural network needed.
    """
    def __init__(self):
        self.prev_gray = None
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        self.feature_params = dict(maxCorners=100, qualityLevel=0.3,
                                   minDistance=7, blockSize=7)

    def estimate(self, frame, vehicle_boxes):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        speed_labels = []

        if self.prev_gray is None:
            self.prev_gray = gray
            return frame, ["—"] * len(vehicle_boxes)

        for i, (x1, y1, x2, y2) in enumerate(vehicle_boxes):
            # Track features only inside the vehicle bounding box
            roi_prev = self.prev_gray[y1:y2, x1:x2]
            if roi_prev.size == 0:
                speed_labels.append("—")
                continue

            p0 = cv2.goodFeaturesToTrack(roi_prev, **self.feature_params)
            if p0 is None:
                speed_labels.append("—")
                continue

            # Offset points back to full frame coords
            p0[:, 0, 0] += x1
            p0[:, 0, 1] += y1

            p1, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, p0, None, **self.lk_params)

            good_new = p1[status == 1]
            good_old = p0[status == 1]

            if len(good_new) == 0:
                speed_labels.append("—")
                continue

            motion = np.mean(np.linalg.norm(good_new - good_old, axis=1))
            label = "Slow" if motion < 2 else "Medium" if motion < 6 else "Fast"
            speed_labels.append(label)

            # Draw flow vectors
            for new, old in zip(good_new, good_old):
                a, b = new.ravel().astype(int)
                c, d = old.ravel().astype(int)
                cv2.arrowedLine(frame, (c, d), (a, b), (0, 255, 180), 1,
                                tipLength=0.4)

        self.prev_gray = gray
        return frame, speed_labels