"""Video and pose utility functions using YOLOv8.

Provides helpers to iterate video frames, extract YOLOv8 Pose keypoints,
and basic sequence synchronization utilities.
"""
from __future__ import annotations

import os
from typing import Generator, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# Load pre-trained small pose model
pose_model = YOLO("yolov8n-pose.pt")


def iter_video_frames(path: str, stride: int = 1) -> Generator[Tuple[np.ndarray, int, float], None, None]:
    """Yield frames from a video.

    Yields BGR frames, frame index, and timestamp seconds.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % stride == 0:
                ts = idx / fps
                yield frame, idx, ts
            idx += 1
    finally:
        cap.release()


def extract_keypoints(video_path: str, stride: int = 1) -> Tuple[List[np.ndarray], List[float]]:
    """Return keypoints array [frames, joints, 2(x,y)] and timestamps from a video."""
    all_keypoints = []
    timestamps: List[float] = []

    for frame, _, ts in iter_video_frames(video_path, stride=stride):
        results = pose_model(frame)  # YOLOv8 model inference on single frame
        if results and len(results) > 0 and results[0].keypoints is not None:
            # Check if keypoints exist and have data
            keypoints = results[0].keypoints
            if keypoints.xy is not None and len(keypoints.xy) > 0:
                kps = keypoints.xy[0].cpu().numpy()  # (17,2)
                # Only add if we have valid keypoints (not all zeros)
                if np.any(kps > 0):
                    all_keypoints.append(kps)
                    timestamps.append(ts)

    return all_keypoints, timestamps


def compute_dtw_distance(series_a: np.ndarray, series_b: np.ndarray) -> float:
    """Compute a simple DTW distance between two 1-D series."""
    from math import inf
    na = len(series_a)
    nb = len(series_b)
    D = np.full((na + 1, nb + 1), inf, dtype=np.float32)
    D[0, 0] = 0.0
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            cost = abs(series_a[i - 1] - series_b[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[na, nb] / (na + nb))
