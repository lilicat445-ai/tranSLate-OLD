import cv2
import os
import numpy as np
import pickle as pkl
import mediapipe as mp
from utils.mediapipe_utils import mediapipe_detection
from pathlib import Path
from mediapipe.tasks.python import BaseOptions
import mediapipe as mp
from mediapipe.tasks.python.vision import (
    HolisticLandmarker,
    HolisticLandmarkerOptions,
    RunningMode,
)

MODEL_PATH = "models/holistic_landmarker.task"

def create_holistic_landmarker(model_path: str = MODEL_PATH) -> HolisticLandmarker:
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
    )
    return HolisticLandmarker.create_from_options(options)

def process_video_frames(video_path: str, landmarker):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    
    frame_index = 0
    results_per_frame = []

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(round((frame_index * 1000.0) / fps))

            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)
            results_per_frame.append(detection_result)
            frame_index += 1
    finally:
            cap.release()

    return results_per_frame

def build_landmark_arrays(results) -> dict[str, np.ndarray]:
    pose_frames = []
    lh_frames = []
    rh_frames = []

    for res in results:
        extracted = extract_landmarks_from_result(res)
        pose_frames.append(extracted["pose"])
        lh_frames.append(extracted["left_hand"])
        rh_frames.append(extracted["right_hand"])

    return {
        "pose": np.stack(pose_frames, axis=0),
        "left_hand": np.stack(lh_frames, axis=0),
        "right_hand": np.stack(rh_frames, axis=0),
    }

def save_video_landmarks(label: str, video_name: str, landmark_list: dict):
    data_path = os.path.join("data", "dataset", label, video_name)
    os.makedirs(data_path, exist_ok=True)

    save_array(landmark_list["pose"], os.path.join(data_path, f"pose_{video_name}.pickle"))
    save_array(landmark_list["left_hand"], os.path.join(data_path, f"lh_{video_name}.pickle"))
    save_array(landmark_list["right_hand"], os.path.join(data_path, f"rh_{video_name}.pickle"))

def _landmarks_to_array(landmarks, num_points: int, dims: int = 3) -> np.ndarray:
    if not landmarks:
        return np.zeros((num_points, dims), dtype=np.float32)

    rows = []
    for lm in landmarks[:num_points]:
        row = [lm.x, lm.y, lm.z] if dims == 3 else [lm.x, lm.y]
        rows.append(row)

    arr = np.array(rows, dtype=np.float32)
    if len(rows) < num_points:
        pad = np.zeros((num_points - len(rows), dims), dtype=np.float32)
        arr = np.vstack([arr, pad])
    return arr


def extract_landmarks_from_result(detection_result) -> dict[str, np.ndarray]:
    return {
        "pose": _landmarks_to_array(getattr(detection_result, "pose_landmarks", None), 33, dims=3),
        "left_hand": _landmarks_to_array(getattr(detection_result, "left_hand_landmarks", None), 21, dims=3),
        "right_hand": _landmarks_to_array(getattr(detection_result, "right_hand_landmarks", None), 21, dims=3),
    }

VIDEO_EXTENSIONS = {".mov", ".mp4"}

def find_video_files(folder_path: str) -> list[Path]:
    folder = Path(folder_path)
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

def landmark_to_array(mp_landmark_list):
    """Return a np array of size (nb_keypoints x 3)"""
    keypoints = []
    for landmark in mp_landmark_list.landmark:
        keypoints.append([landmark.x, landmark.y, landmark.z])
    return np.nan_to_num(keypoints)


def extract_landmarks(results):
    """Extract the results of both hands and convert them to a np array of size
    if a hand doesn't appear, return an array of zeros

    :param results: mediapipe object that contains the 3D position of all keypoints
    :return: Two np arrays of size (1, 21 * 3) = (1, nb_keypoints * nb_coordinates) corresponding to both hands
    """
    pose = landmark_to_array(results.pose_landmarks).reshape(99).tolist()

    left_hand = np.zeros(63).tolist()
    if results.left_hand_landmarks:
        left_hand = landmark_to_array(results.left_hand_landmarks).reshape(63).tolist()

    right_hand = np.zeros(63).tolist()
    if results.right_hand_landmarks:
        right_hand = (
            landmark_to_array(results.right_hand_landmarks).reshape(63).tolist()
        )
    return pose, left_hand, right_hand

def find_video_path(sign_name: str, video_name: str) -> str:
    base_dir = os.path.join("data", "videos", sign_name)
    for ext in (".mov", ".mp4", ".MOV", ".MP4"):
        candidate = os.path.join(base_dir, f"{video_name}{ext}")
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"No video found for '{video_name}' in '{base_dir}'")

def save_landmarks_from_video(sign_name: str, video_name: str):
    landmark_list = {"pose": [], "left_hand": [], "right_hand": []}
    video_path = find_video_path(sign_name, video_name)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    with mp.solutions.holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                # Make detections
                image, results = mediapipe_detection(frame, holistic)

                # Store results
                pose, left_hand, right_hand = extract_landmarks(results)
                landmark_list["pose"].append(pose)
                landmark_list["left_hand"].append(left_hand)
                landmark_list["right_hand"].append(right_hand)
            else:
                break
        cap.release()

    # Create the folder of the sign if it doesn't exists
    path = os.path.join("data", "dataset", sign_name)
    if not os.path.exists(path):
        os.mkdir(path)

    # Create the folder of the video data if it doesn't exists
    data_path = os.path.join(path, video_name)
    if not os.path.exists(data_path):
        os.mkdir(data_path)

    # Saving the landmark_list in the correct folder
    save_array(
        landmark_list["pose"], os.path.join(data_path, f"pose_{video_name}.pickle")
    )
    save_array(
        landmark_list["left_hand"], os.path.join(data_path, f"lh_{video_name}.pickle")
    )
    save_array(
        landmark_list["right_hand"], os.path.join(data_path, f"rh_{video_name}.pickle")
    )


def save_array(arr, path):
    file = open(path, "wb")
    pkl.dump(arr, file)
    file.close()


def load_array(path):
    file = open(path, "rb")
    arr = pkl.load(file)
    file.close()
    return np.array(arr)
