import os
import cv2

video_path = os.path.join("data", "videos", "thank_you", "thank_you1.mov")
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {video_path}")

frames = 0
while True:
    ret, _ = cap.read()
    if not ret:
        break
    frames += 1

cap.release()
print(f"Opened {video_path} successfully - total frames: {frames}")