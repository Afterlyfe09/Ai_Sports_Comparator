"""Scoring utilities for pose comparison metrics.

Computes a final score in range [1, 100] using weighted metrics and
produces simple improvement suggestions.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

WEIGHTS = {
	"posture": 0.60,
	"timing": 0.30,
	"smoothness": 0.10,
}


def clamp01(x: float) -> float:
	return max(0.0, min(1.0, float(x)))


def compute_final_score(posture_acc: float, timing_cons: float, smoothness: float) -> Tuple[int, Dict[str, int]]:
	"""Aggregate metrics into final 1..100 score and per-metric subscores."""
	p = clamp01(posture_acc)
	t = clamp01(timing_cons)
	s = clamp01(smoothness)
	subscores = {
		"Posture Accuracy": int(round(p * 100)),
		"Timing Consistency": int(round(t * 100)),
		"Smoothness": int(round(s * 100)),
	}
	final_score = int(round(WEIGHTS["posture"] * subscores["Posture Accuracy"]
						 + WEIGHTS["timing"] * subscores["Timing Consistency"]
						 + WEIGHTS["smoothness"] * subscores["Smoothness"]))
	final_score = max(1, min(100, final_score))
	return final_score, subscores


def improvement_suggestions(angle_errors_deg: np.ndarray) -> List[str]:
	"""Generate simple text suggestions based on angle deviations.

	Parameters
	----------
	angle_errors_deg : np.ndarray
		Array of per-joint mean absolute angle errors in degrees.
	"""
	suggestions: List[str] = []
	joint_names = [
		"Left Elbow", "Right Elbow", "Left Knee", "Right Knee",
		"Left Hip", "Right Hip", "Left Shoulder", "Right Shoulder",
	]
	thresholds = [15, 15, 15, 15, 15, 15, 15, 15]
	for name, err, th in zip(joint_names, angle_errors_deg[: len(joint_names)], thresholds):
		if np.isnan(err):
			continue
		if err > th:
			suggestions.append(f"Your {name.lower()} deviates by ~{int(round(err))}° from reference.")
	if not suggestions:
		suggestions.append("Great alignment overall. Keep consistent form and cadence.")
	return suggestions



