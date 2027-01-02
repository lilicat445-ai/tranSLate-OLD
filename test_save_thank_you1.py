import os
from pathlib import Path
from utils.landmark_utils import (
    build_landmark_arrays,
    create_holistic_landmarker,
    load_array,
    process_video_frames,
    save_array,
)

label = "thank_you"
video_name = "thank_you1"

# Find thank_you1 whether it ends in .mov or .mp4
video_path = None
for ext in (".mov", ".mp4", ".MOV", ".MP4"):
    candidate = Path("data/videos") / label / f"{video_name}{ext}"
    if candidate.exists():
        video_path = str(candidate)
        break

assert video_path is not None, f"Could not find {video_name}.mov or {video_name}.mp4 under data/videos/{label}/"

landmarker = create_holistic_landmarker()
try:
    results = process_video_frames(video_path, landmarker)
finally:
    landmarker.close()

arrays = build_landmark_arrays(results)

data_path = os.path.join("data", "dataset", label, video_name)
os.makedirs(data_path, exist_ok=True)

save_array(arrays["pose"], os.path.join(data_path, f"pose_{video_name}.pickle"))
save_array(arrays["left_hand"], os.path.join(data_path, f"lh_{video_name}.pickle"))
save_array(arrays["right_hand"], os.path.join(data_path, f"rh_{video_name}.pickle"))

loaded_pose = load_array(os.path.join(data_path, f"pose_{video_name}.pickle"))
loaded_lh = load_array(os.path.join(data_path, f"lh_{video_name}.pickle"))
loaded_rh = load_array(os.path.join(data_path, f"rh_{video_name}.pickle"))

print("Saved to:", data_path)
print("Loaded shapes -> pose:", loaded_pose.shape, "lh:", loaded_lh.shape, "rh:", loaded_rh.shape)