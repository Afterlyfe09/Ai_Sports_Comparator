"""Face recognition-based user enrollment and verification.

Supports multiple backends in order of preference:
1) face_recognition (dlib-based)
2) DeepFace (Facenet512)
3) Fallback: naive OpenCV histogram (weak)

Encodings are saved in `user_data/encodings.json` as lists.
"""
from __future__ import annotations

import os
import json
from typing import Optional, Tuple

import cv2
import numpy as np

# Try primary backend: face_recognition
try:
	import face_recognition  # type: ignore
	BACKEND = "face_recognition"
except Exception:  # pragma: no cover - import dependent on environment
	face_recognition = None  # type: ignore
	# Try secondary backend: DeepFace
	try:
		from deepface import DeepFace  # type: ignore
		BACKEND = "deepface"
	except Exception:  # pragma: no cover
		DeepFace = None  # type: ignore
		BACKEND = "opencv_fallback"

USER_DATA_DIR = os.path.join(os.path.dirname(__file__), "user_data")
ENCODINGS_FILE = os.path.join(USER_DATA_DIR, "encodings.json")


def _load_encodings() -> dict:
	if not os.path.exists(ENCODINGS_FILE):
		return {}
	with open(ENCODINGS_FILE, "r", encoding="utf-8") as f:
		data = json.load(f)
	return {k: np.array(v, dtype=np.float32) for k, v in data.items()}


def _save_encodings(data: dict) -> None:
	serializable = {k: v.tolist() for k, v in data.items()}
	os.makedirs(USER_DATA_DIR, exist_ok=True)
	with open(ENCODINGS_FILE, "w", encoding="utf-8") as f:
		json.dump(serializable, f)


def _encode_with_face_recognition(image_bgr: np.ndarray) -> Optional[np.ndarray]:
	if face_recognition is None:
		return None
	rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
	locs = face_recognition.face_locations(rgb, model="hog")
	if not locs:
		return None
	encs = face_recognition.face_encodings(rgb, known_face_locations=locs)
	if not encs:
		return None
	# select the largest face
	areas = [abs((b - t) * (r - l)) for t, r, b, l in locs]
	return np.array(encs[int(np.argmax(areas))], dtype=np.float32)


def _encode_with_deepface(image_bgr: np.ndarray) -> Optional[np.ndarray]:
	if DeepFace is None:
		return None
	try:
		reps = DeepFace.represent(
			img_path=image_bgr,
			model_name="Facenet512",
			detector_backend="retinaface",
			enforce_detection=False,
		)
		if not reps:
			return None
		# reps may be a list of dicts with 'embedding'
		vec = reps[0]["embedding"] if isinstance(reps, list) else reps["embedding"]
		return np.array(vec, dtype=np.float32)
	except Exception:
		return None


def _encode_with_opencv(image_bgr: np.ndarray) -> Optional[np.ndarray]:
	# very weak fallback: color histogram as pseudo-encoding
	try:
		hist = []
		for ch in cv2.split(cv2.resize(image_bgr, (160, 160))):
			h = cv2.calcHist([ch], [0], None, [32], [0, 256])
			h = cv2.normalize(h, None).flatten()
			hist.append(h)
		return np.concatenate(hist).astype(np.float32)
	except Exception:
		return None


def encode_face(image_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
	"""Encode a face image using the best available backend.

	Returns the encoding and the backend name used.
	"""
	if BACKEND == "face_recognition":
		enc = _encode_with_face_recognition(image_bgr)
		if enc is not None:
			return enc, BACKEND
		# fallback chain
	if BACKEND in ("deepface", "opencv_fallback"):
		enc = _encode_with_deepface(image_bgr)
		if enc is not None:
			return enc, "deepface"
		enc = _encode_with_opencv(image_bgr)
		return enc, "opencv_fallback"
	return None, "unknown"


def capture_webcam_face(frame_count: int = 30) -> Optional[np.ndarray]:
	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		return None
	try:
		for _ in range(frame_count):
			ret, frame = cap.read()
			if not ret:
				continue
			enc, _ = encode_face(frame)
			if enc is not None:
				return enc
	finally:
		cap.release()
	return None


def enroll_user(username: str, encoding: Optional[np.ndarray] = None) -> bool:
	if not username:
		return False
	if encoding is None:
		encoding = capture_webcam_face()
	if encoding is None:
		return False
	db = _load_encodings()
	db[username] = encoding
	_save_encodings(db)
	return True


def _best_video_encoding(video_path: str, sample_stride: int = 10) -> Optional[np.ndarray]:
	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		return None
	frame_idx = 0
	best_vec: Optional[np.ndarray] = None
	best_score = -1.0
	try:
		while True:
			ret, frame = cap.read()
			if not ret:
				break
			if frame_idx % sample_stride != 0:
				frame_idx += 1
				continue
			enc, backend = encode_face(frame)
			if enc is None:
				frame_idx += 1
				continue
			# Prefer frames with larger detected faces when using face_recognition.
			score = 1.0 if backend != "face_recognition" else 2.0
			if score > best_score:
				best_score = score
				best_vec = enc
			frame_idx += 1
	finally:
		cap.release()
	return best_vec


def _distance(a: np.ndarray, b: np.ndarray, backend: str) -> float:
	if backend == "face_recognition":
		return float(np.linalg.norm(a - b))
	if backend == "deepface":
		# cosine distance
		na = a / (np.linalg.norm(a) + 1e-6)
		nb = b / (np.linalg.norm(b) + 1e-6)
		return float(1.0 - float(np.dot(na, nb)))
	# histogram distance (Bhattacharyya)
	return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def verify_face_in_video(video_path: str, username: str, tolerance: float = 0.6) -> bool:
	if not os.path.exists(video_path):
		return False
	db = _load_encodings()
	if username not in db:
		return False
	user_vec = db[username]
	video_vec = _best_video_encoding(video_path)
	if video_vec is None:
		return False
	backend = BACKEND if BACKEND != "opencv_fallback" else "opencv_fallback"
	d = _distance(user_vec, video_vec, "deepface" if len(user_vec) > 128 else backend)
	# Set backend-specific thresholds
	if backend == "face_recognition" and len(user_vec) == 128:
		return d <= tolerance  # default 0.6
	if backend == "deepface" or len(user_vec) == 512:
		return d <= 0.25  # cosine distance threshold (tunable)
	# fallback threshold for histogram distance
	return d <= 0.3
