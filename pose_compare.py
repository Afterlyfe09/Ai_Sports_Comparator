"""Pose comparison utilities.

Provides functions to compute joint angles from MediaPipe keypoints,
compare user vs reference sequences, and compute posture, timing,
and smoothness metrics in [0, 1].
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from utils.video_utils import compute_dtw_distance


# YOLO Pose landmark indices (17 keypoints)
LMS = {
	"nose": 0,
	"left_eye": 1,
	"right_eye": 2,
	"left_ear": 3,
	"right_ear": 4,
	"left_shoulder": 5,
	"right_shoulder": 6,
	"left_elbow": 7,
	"right_elbow": 8,
	"left_wrist": 9,
	"right_wrist": 10,
	"left_hip": 11,
	"right_hip": 12,
	"left_knee": 13,
	"right_knee": 14,
	"left_ankle": 15,
	"right_ankle": 16,
}


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
	"""Return angle ABC in degrees given 2D points (x, y)."""
	ba = a - b
	bc = c - b
	nba = ba / (np.linalg.norm(ba) + 1e-6)
	nbc = bc / (np.linalg.norm(bc) + 1e-6)
	cosang = np.clip(np.dot(nba, nbc), -1.0, 1.0)
	return float(np.degrees(np.arccos(cosang)))


def joints_from_keypoints(kp: np.ndarray) -> Dict[str, float]:
	"""Compute key joint angles from a (17, 2) keypoint array.

	Returns degrees for elbows, knees, hips, and shoulders.
	"""
	xy = kp[:, :2]
	def p(idx: int) -> np.ndarray:
		return xy[idx]
	return {
		"left_elbow": _angle(p(LMS["left_shoulder"]), p(LMS["left_elbow"]), p(LMS["left_wrist"])) ,
		"right_elbow": _angle(p(LMS["right_shoulder"]), p(LMS["right_elbow"]), p(LMS["right_wrist"])) ,
		"left_knee": _angle(p(LMS["left_hip"]), p(LMS["left_knee"]), p(LMS["left_ankle"])) ,
		"right_knee": _angle(p(LMS["right_hip"]), p(LMS["right_knee"]), p(LMS["right_ankle"])) ,
		"left_hip": _angle(p(LMS["left_shoulder"]), p(LMS["left_hip"]), p(LMS["left_knee"])) ,
		"right_hip": _angle(p(LMS["right_shoulder"]), p(LMS["right_hip"]), p(LMS["right_knee"])) ,
		"left_shoulder": _angle(p(LMS["left_elbow"]), p(LMS["left_shoulder"]), p(LMS["left_hip"])) ,
		"right_shoulder": _angle(p(LMS["right_elbow"]), p(LMS["right_shoulder"]), p(LMS["right_hip"])) ,
	}


def sequence_from_keypoints(keypoints: List[np.ndarray]) -> Dict[str, np.ndarray]:
	"""Convert list of keypoints to per-joint angle time series (degrees)."""
	series: Dict[str, List[float]] = {
		"left_elbow": [], "right_elbow": [],
		"left_knee": [], "right_knee": [],
		"left_hip": [], "right_hip": [],
		"left_shoulder": [], "right_shoulder": [],
	}
	for kp in keypoints:
		angles = joints_from_keypoints(kp)
		for k in series:
			series[k].append(angles[k])
	return {k: np.array(v, dtype=np.float32) for k, v in series.items()}


def compare_sequences(ref_series: Dict[str, np.ndarray], usr_series: Dict[str, np.ndarray]) -> Dict[str, float]:
	"""Compute mean absolute angle error per joint after naive resampling.

	Returns per-joint error (degrees).
	"""
	errors: Dict[str, float] = {}
	for joint, ref in ref_series.items():
		usr = usr_series[joint]
		if len(ref) == 0 or len(usr) == 0:
			errors[joint] = np.nan
			continue
		# Simple temporal alignment by linear resampling to common length
		L = max(1, max(len(ref), len(usr)))
		ref_rs = np.interp(np.linspace(0, 1, L), np.linspace(0, 1, len(ref)), ref)
		usr_rs = np.interp(np.linspace(0, 1, L), np.linspace(0, 1, len(usr)), usr)
		errors[joint] = float(np.mean(np.abs(ref_rs - usr_rs)))
	return errors


def timing_consistency(ref_series: Dict[str, np.ndarray], usr_series: Dict[str, np.ndarray]) -> float:
	"""Estimate timing consistency via DTW on averaged joint angle envelope.

	Returns a value in [0, 1] where 1 is best.
	"""
	# Average across joints to get a single 1-D motion curve
	ref_stack = np.stack([v for v in ref_series.values() if len(v) > 0], axis=0)
	usr_stack = np.stack([v for v in usr_series.values() if len(v) > 0], axis=0)
	ref_curve = ref_stack.mean(axis=0)
	usr_curve = usr_stack.mean(axis=0)
	# Normalize to zero-mean unit-variance to focus on timing
	def z(x: np.ndarray) -> np.ndarray:
		return (x - x.mean()) / (x.std() + 1e-6)
	dist = compute_dtw_distance(z(ref_curve), z(usr_curve))
	# Map distance to [0,1] with a soft threshold
	return float(np.exp(-dist))


def smoothness_metric(series: Dict[str, np.ndarray]) -> float:
	"""Compute smoothness as inverse mean jerk (second derivative magnitude).

	Returns [0, 1], where 1 is smoothest.
	"""
	jerks = []
	for v in series.values():
		if len(v) < 3:
			continue
		acc = np.abs(np.diff(v, n=2))
		jerks.append(acc.mean())
	if not jerks:
		return 0.5
	m = float(np.mean(jerks))
	return float(1.0 / (1.0 + m / 10.0))


def aggregate_metrics(ref_kps: List[np.ndarray], usr_kps: List[np.ndarray]) -> Tuple[float, float, float, np.ndarray]:
	"""Compute posture, timing, smoothness and per-joint errors.

	Returns
	-------
	posture_acc : float in [0, 1]
	timing_cons : float in [0, 1]
	smoothness : float in [0, 1]
	mean_errors_deg : np.ndarray per-joint MAE (fixed joint order)
	"""
	ref_series = sequence_from_keypoints(ref_kps)
	usr_series = sequence_from_keypoints(usr_kps)
	errors = compare_sequences(ref_series, usr_series)
	joint_order = [
		"left_elbow", "right_elbow", "left_knee", "right_knee",
		"left_hip", "right_hip", "left_shoulder", "right_shoulder",
	]
	err_arr = np.array([errors[j] for j in joint_order], dtype=np.float32)
	# Convert mean joint error to posture accuracy via sigmoid mapping
	mean_err = float(np.nanmean(err_arr)) if np.isfinite(err_arr).any() else 45.0
	posture_acc = float(1.0 / (1.0 + (mean_err / 20.0)))
	timing = timing_consistency(ref_series, usr_series)
	smooth = smoothness_metric(usr_series)
	return posture_acc, timing, smooth, err_arr
