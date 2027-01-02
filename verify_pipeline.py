import glob
import os
from utils.landmark_utils import (
    create_holistic_landmarker,
    extract_landmarks_from_result,
    process_video_frames,
)

video_path = "data/videos/thank_you/thank_you1.mov"
assert os.path.exists(video_path), f"Missing test video: {video_path}"

landmarker = create_holistic_landmarker()
try:
    results = process_video_frames(video_path, landmarker)
finally:
    landmarker.close()

assert len(results) > 0, "No frames were processed"
extracted = extract_landmarks_from_result(results[0])

assert extracted["pose"].shape == (33,3), f"Unexpected pose shape: {extracted['pose'].shape}"
assert extracted["left_hand"].shape == (21, 3), f"Unexpected left_hand shape: {extracted['left_hand'].shape}"
assert extracted["right_hand"].shape == (21, 3), f"Unexpected right_hand shape: {extracted['right_hand'].shape}"

print("Frames processed:", len(results))
print("Shape verified:", {k: v.shape for k, v in extracted.items()})

pickle_files = glob.glob("data/dataset/thank_you/thank_you1/*.pickle")
print("Existing pickle files for thank_you1:", len(pickle_files))