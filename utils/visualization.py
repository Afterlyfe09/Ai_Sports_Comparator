"""Visualization utilities: charts and overlays for results.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt


def angle_error_bar_chart(angle_errors_deg: np.ndarray) -> plt.Figure:
	"""Create a bar chart figure for per-joint angle errors."""
	joint_names = [
		"Left Elbow", "Right Elbow", "Left Knee", "Right Knee",
		"Left Hip", "Right Hip", "Left Shoulder", "Right Shoulder",
	]
	vals = angle_errors_deg[: len(joint_names)]
	x = np.arange(len(joint_names))
	fig, ax = plt.subplots(figsize=(8, 4))
	ax.bar(x, vals, color="#4e79a7")
	ax.set_xticks(x)
	ax.set_xticklabels(joint_names, rotation=30, ha="right")
	ax.set_ylabel("Mean Abs Error (deg)")
	ax.set_ylim(0, max(20, float(np.nanmax(vals)) + 5))
	ax.grid(axis="y", alpha=0.3)
	fig.tight_layout()
	return fig


def comparison_curve_figure(ref_curve: Sequence[float], usr_curve: Sequence[float]) -> plt.Figure:
	"""Plot normalized reference vs user motion curves over normalized time."""
	ref_curve = np.asarray(ref_curve, dtype=np.float32)
	usr_curve = np.asarray(usr_curve, dtype=np.float32)
	L = max(10, max(len(ref_curve), len(usr_curve)))
	t = np.linspace(0, 1, L)
	ref_rs = np.interp(t, np.linspace(0, 1, len(ref_curve)), ref_curve)
	usr_rs = np.interp(t, np.linspace(0, 1, len(usr_curve)), usr_curve)
	# z-normalize for visual comparison
	def z(x: np.ndarray) -> np.ndarray:
		return (x - x.mean()) / (x.std() + 1e-6)
	ref_z = z(ref_rs)
	usr_z = z(usr_rs)
	fig, ax = plt.subplots(figsize=(8, 3))
	ax.plot(t, ref_z, label="Reference", color="#1f77b4")
	ax.plot(t, usr_z, label="User", color="#ff7f0e", alpha=0.9)
	ax.set_xlabel("Normalized time")
	ax.set_ylabel("Normalized motion")
	ax.legend()
	ax.grid(alpha=0.3)
	fig.tight_layout()
	return fig


def prediction_curve_figure(ref_curve: Sequence[float], usr_curve: Sequence[float]) -> plt.Figure:
	"""Plot a running 'prediction' of score based on instantaneous error.

	Instantaneous error = |ref - user| after resampling and z-normalization,
	mapped to score via 100 / (1 + err/2).
	"""
	ref_curve = np.asarray(ref_curve, dtype=np.float32)
	usr_curve = np.asarray(usr_curve, dtype=np.float32)
	L = max(10, max(len(ref_curve), len(usr_curve)))
	t = np.linspace(0, 1, L)
	ref_rs = np.interp(t, np.linspace(0, 1, len(ref_curve)), ref_curve)
	usr_rs = np.interp(t, np.linspace(0, 1, len(usr_curve)), usr_curve)
	def z(x: np.ndarray) -> np.ndarray:
		return (x - x.mean()) / (x.std() + 1e-6)
	ref_z = z(ref_rs)
	usr_z = z(usr_rs)
	err = np.abs(ref_z - usr_z)
	inst_score = 100.0 / (1.0 + (err / 2.0))
	fig, ax = plt.subplots(figsize=(8, 3))
	ax.plot(t, inst_score, color="#2ca02c")
	ax.set_xlabel("Normalized time")
	ax.set_ylabel("Predicted score")
	ax.set_ylim(0, 100)
	ax.grid(alpha=0.3)
	fig.tight_layout()
	return fig

