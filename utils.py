import cv2
import os
from datetime import datetime

def save_screenshot(frame, folder="violations"):
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = os.path.join(folder, f"violation_{timestamp}.png")
    cv2.imwrite(path, frame)
    print(f"[VIOLATION] Screenshot saved: {path}")
    return path