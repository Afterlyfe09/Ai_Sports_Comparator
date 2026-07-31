"""Compare different human body detection models and determine the best one.

This script evaluates multiple pose detection models (YOLOv8, MediaPipe) on:
- Detection accuracy (keypoint detection rate)
- Processing speed (FPS)
- Keypoint confidence/quality
- Frame-to-frame consistency
- Overall performance score

Usage:
    python compare_models.py --video path/to/video.mp4 --out comparison_results.png
"""
from __future__ import annotations

import os
import argparse
import time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Try to import MediaPipe, handle gracefully if not available
MEDIAPIPE_AVAILABLE = False
MEDIAPIPE_HAS_SOLUTIONS = False
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    # Check if it has the old solutions API
    if hasattr(mp, 'solutions'):
        MEDIAPIPE_HAS_SOLUTIONS = True
except ImportError:
    pass


@dataclass
class ModelMetrics:
    """Metrics for a pose detection model."""
    name: str
    detection_rate: float  # Percentage of frames with valid detections
    avg_fps: float  # Average frames per second
    avg_confidence: float  # Average keypoint confidence
    consistency_score: float  # Frame-to-frame stability (0-1)
    total_frames: int
    detected_frames: int
    avg_inference_time: float  # milliseconds
    keypoint_count: int  # Number of keypoints detected


class YOLOPoseDetector:
    """YOLOv8 Pose detection wrapper."""
    
    def __init__(self, model_path: str = "yolov8n-pose.pt"):
        self.model = YOLO(model_path)
        self.name = "YOLOv8-Pose"
        self.keypoint_count = 17
    
    def detect(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """Detect pose keypoints in frame. Returns (keypoints, confidence)."""
        results = self.model(frame, verbose=False)
        if results and len(results) > 0 and results[0].keypoints is not None:
            keypoints = results[0].keypoints
            if keypoints.xy is not None and len(keypoints.xy) > 0:
                kps = keypoints.xy[0].cpu().numpy()  # (17, 2)
                conf = float(keypoints.conf[0].cpu().numpy().mean()) if keypoints.conf is not None else 0.5
                if np.any(kps > 0):
                    return kps, conf
        return None, 0.0
    
    def get_inference_time(self, frame: np.ndarray) -> float:
        """Measure inference time in milliseconds."""
        start = time.perf_counter()
        _ = self.model(frame, verbose=False)
        return (time.perf_counter() - start) * 1000


class MediaPipePoseDetector:
    """MediaPipe Pose detection wrapper."""
    
    def __init__(self, min_detection_confidence: float = 0.5):
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("MediaPipe is not installed. Install it with: pip install mediapipe")
        if not MEDIAPIPE_HAS_SOLUTIONS:
            raise ImportError(
                "MediaPipe solutions API not available. "
                "Your MediaPipe version uses the tasks API. "
                "For pose detection comparison, YOLOv8 is recommended."
            )
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )
        self.name = "MediaPipe-Pose"
        self.keypoint_count = 33
        # MediaPipe to YOLO-like mapping (17 keypoints: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)
        # MediaPipe landmarks: 0=nose, 2=left_eye, 5=left_ear, 7=right_eye, 8=right_ear,
        # 11=left_shoulder, 12=right_shoulder, 13=left_elbow, 14=right_elbow,
        # 15=left_wrist, 16=right_wrist, 23=left_hip, 24=right_hip,
        # 25=left_knee, 26=right_knee, 27=left_ankle, 28=right_ankle
        self.mp_to_yolo_indices = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    
    def detect(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """Detect pose keypoints in frame. Returns (keypoints, confidence)."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)
        
        if results.pose_landmarks:
            h, w = frame.shape[:2]
            landmarks = results.pose_landmarks.landmark
            
            # Extract key 17 points similar to YOLO format
            kps = []
            confidences = []
            for idx in self.mp_to_yolo_indices:
                if idx < len(landmarks):
                    lm = landmarks[idx]
                    kps.append([lm.x * w, lm.y * h])
                    confidences.append(lm.visibility)
            
            if kps:
                kps_array = np.array(kps, dtype=np.float32)
                avg_conf = float(np.mean(confidences))
                return kps_array, avg_conf
        
        return None, 0.0
    
    def get_inference_time(self, frame: np.ndarray) -> float:
        """Measure inference time in milliseconds."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        _ = self.pose.process(frame_rgb)
        return (time.perf_counter() - start) * 1000


def compute_consistency(keypoints_list: List[np.ndarray]) -> float:
    """Compute frame-to-frame consistency score (0-1, higher is better)."""
    if len(keypoints_list) < 2:
        return 0.0
    
    # Compute velocity (change in position) for each keypoint
    velocities = []
    for i in range(1, len(keypoints_list)):
        kp_prev = keypoints_list[i-1]
        kp_curr = keypoints_list[i]
        if kp_prev.shape == kp_curr.shape:
            vel = np.linalg.norm(kp_curr - kp_prev, axis=1)
            velocities.append(vel)
    
    if not velocities:
        return 0.0
    
    # Lower variance in velocities = more consistent
    all_vels = np.concatenate(velocities)
    vel_std = np.std(all_vels)
    # Normalize: lower std = higher consistency
    # Use exponential decay: consistency = exp(-std/scale)
    consistency = float(np.exp(-vel_std / 50.0))
    return np.clip(consistency, 0.0, 1.0)


def evaluate_model(detector, video_path: str, stride: int = 2) -> ModelMetrics:
    """Evaluate a pose detection model on a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    
    inference_times = []
    confidences = []
    keypoints_list = []
    detected_count = 0
    total_count = 0
    
    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % stride == 0:
                total_count += 1
                
                # Measure inference time
                inf_time = detector.get_inference_time(frame)
                inference_times.append(inf_time)
                
                # Detect keypoints
                kps, conf = detector.detect(frame)
                
                if kps is not None:
                    detected_count += 1
                    confidences.append(conf)
                    keypoints_list.append(kps)
            
            frame_idx += 1
    finally:
        cap.release()
    
    # Calculate metrics
    detection_rate = (detected_count / total_count * 100) if total_count > 0 else 0.0
    avg_fps = 1000.0 / np.mean(inference_times) if inference_times else 0.0
    avg_confidence = np.mean(confidences) if confidences else 0.0
    consistency = compute_consistency(keypoints_list) if len(keypoints_list) > 1 else 0.0
    avg_inf_time = np.mean(inference_times) if inference_times else float('inf')
    
    return ModelMetrics(
        name=detector.name,
        detection_rate=detection_rate,
        avg_fps=avg_fps,
        avg_confidence=avg_confidence,
        consistency_score=consistency,
        total_frames=total_count,
        detected_frames=detected_count,
        avg_inference_time=avg_inf_time,
        keypoint_count=detector.keypoint_count
    )


def compute_overall_score(metrics: ModelMetrics) -> float:
    """Compute overall performance score (0-100, higher is better)."""
    # Weighted combination:
    # - Detection rate: 30% (most important - need to detect poses)
    # - Speed (FPS): 25% (real-time performance)
    # - Confidence: 20% (quality of detections)
    # - Consistency: 25% (stability)
    
    # Normalize FPS (assume 30 FPS is good, scale accordingly)
    fps_score = min(metrics.avg_fps / 30.0, 1.0) * 100
    
    overall = (
        metrics.detection_rate * 0.30 +
        fps_score * 0.25 +
        metrics.avg_confidence * 100 * 0.20 +
        metrics.consistency_score * 100 * 0.25
    )
    
    return float(overall)


def create_comparison_plot(metrics_list: List[ModelMetrics], output_path: str) -> None:
    """Create a comprehensive comparison visualization."""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    model_names = [m.name for m in metrics_list]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # 1. Overall Score (bar chart)
    ax1 = fig.add_subplot(gs[0, :])
    scores = [compute_overall_score(m) for m in metrics_list]
    bars = ax1.bar(model_names, scores, color=colors[:len(model_names)])
    ax1.set_title("Overall Performance Score (Higher is Better)", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Score (0-100)")
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # Highlight best model
    best_idx = np.argmax(scores)
    bars[best_idx].set_color('#2ca02c')
    bars[best_idx].set_edgecolor('black')
    bars[best_idx].set_linewidth(2)
    
    # 2. Detection Rate
    ax2 = fig.add_subplot(gs[1, 0])
    detection_rates = [m.detection_rate for m in metrics_list]
    ax2.bar(model_names, detection_rates, color=colors[:len(model_names)])
    ax2.set_title("Detection Rate (%)")
    ax2.set_ylabel("Percentage")
    ax2.set_ylim(0, 100)
    ax2.grid(axis='y', alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Processing Speed (FPS)
    ax3 = fig.add_subplot(gs[1, 1])
    fps_values = [m.avg_fps for m in metrics_list]
    ax3.bar(model_names, fps_values, color=colors[:len(model_names)])
    ax3.set_title("Processing Speed (FPS)")
    ax3.set_ylabel("Frames per Second")
    ax3.grid(axis='y', alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Average Confidence
    ax4 = fig.add_subplot(gs[1, 2])
    confidences = [m.avg_confidence for m in metrics_list]
    ax4.bar(model_names, confidences, color=colors[:len(model_names)])
    ax4.set_title("Average Keypoint Confidence")
    ax4.set_ylabel("Confidence (0-1)")
    ax4.set_ylim(0, 1)
    ax4.grid(axis='y', alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    # 5. Consistency Score
    ax5 = fig.add_subplot(gs[2, 0])
    consistencies = [m.consistency_score for m in metrics_list]
    ax5.bar(model_names, consistencies, color=colors[:len(model_names)])
    ax5.set_title("Frame-to-Frame Consistency")
    ax5.set_ylabel("Score (0-1)")
    ax5.set_ylim(0, 1)
    ax5.grid(axis='y', alpha=0.3)
    ax5.tick_params(axis='x', rotation=45)
    
    # 6. Inference Time
    ax6 = fig.add_subplot(gs[2, 1])
    inf_times = [m.avg_inference_time for m in metrics_list]
    ax6.bar(model_names, inf_times, color=colors[:len(model_names)])
    ax6.set_title("Average Inference Time")
    ax6.set_ylabel("Time (ms)")
    ax6.grid(axis='y', alpha=0.3)
    ax6.tick_params(axis='x', rotation=45)
    
    # 7. Detection Statistics Table
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    
    table_data = []
    for m in metrics_list:
        table_data.append([
            m.name,
            f"{m.detected_frames}/{m.total_frames}",
            f"{m.keypoint_count}",
            f"{m.avg_inference_time:.2f} ms"
        ])
    
    table = ax7.table(
        cellText=table_data,
        colLabels=['Model', 'Detections', 'Keypoints', 'Avg Time'],
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    ax7.set_title("Detection Statistics", fontweight='bold')
    
    # Add best model annotation
    best_model = metrics_list[best_idx]
    best_score = scores[best_idx]
    fig.suptitle(
        f"Human Body Detection Model Comparison\n"
        f"Best Model: {best_model.name} (Score: {best_score:.1f}/100)",
        fontsize=16,
        fontweight='bold',
        y=0.98
    )
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Comparison results saved to: {output_path}")


def print_summary(metrics_list: List[ModelMetrics]) -> None:
    """Print a text summary of the comparison."""
    print("\n" + "="*80)
    print("HUMAN BODY DETECTION MODEL COMPARISON SUMMARY")
    print("="*80)
    
    scores = [compute_overall_score(m) for m in metrics_list]
    best_idx = np.argmax(scores)
    
    for i, (metrics, score) in enumerate(zip(metrics_list, scores)):
        marker = "[BEST]" if i == best_idx else ""
        print(f"\n{metrics.name} {marker}")
        print(f"  Overall Score: {score:.2f}/100")
        print(f"  Detection Rate: {metrics.detection_rate:.1f}% ({metrics.detected_frames}/{metrics.total_frames} frames)")
        print(f"  Processing Speed: {metrics.avg_fps:.2f} FPS")
        print(f"  Average Confidence: {metrics.avg_confidence:.3f}")
        print(f"  Consistency Score: {metrics.consistency_score:.3f}")
        print(f"  Average Inference Time: {metrics.avg_inference_time:.2f} ms")
        print(f"  Keypoints Detected: {metrics.keypoint_count}")
    
    print("\n" + "="*80)
    print(f"WINNER: {metrics_list[best_idx].name} with score {scores[best_idx]:.2f}/100")
    print("="*80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare human body detection models and determine the best one"
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to test video file"
    )
    parser.add_argument(
        "--out",
        default="model_comparison.png",
        help="Output image path for comparison results"
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=2,
        help="Frame sampling stride (process every Nth frame)"
    )
    args = parser.parse_args()
    
    # Validate video path
    if not os.path.exists(args.video):
        print(f"❌ Error: Video file not found: {args.video}")
        raise SystemExit(1)
    
    print(f"📹 Processing video: {args.video}")
    print(f"📊 Evaluating pose detection models...\n")
    
    # Initialize detectors
    detectors = [YOLOPoseDetector()]
    
    # Add MediaPipe if available and compatible
    if MEDIAPIPE_AVAILABLE and MEDIAPIPE_HAS_SOLUTIONS:
        try:
            detectors.append(MediaPipePoseDetector())
        except Exception as e:
            print(f"⚠️  Could not initialize MediaPipe: {e}")
    elif MEDIAPIPE_AVAILABLE:
        print("⚠️  MediaPipe installed but uses new tasks API. Skipping MediaPipe evaluation.")
        print("   Note: For comparison, YOLOv8 provides comprehensive pose detection.")
    else:
        print("⚠️  MediaPipe not available. Skipping MediaPipe evaluation.")
    
    # Evaluate each model
    all_metrics = []
    for detector in detectors:
        print(f"⏳ Evaluating {detector.name}...")
        try:
            metrics = evaluate_model(detector, args.video, stride=args.stride)
            all_metrics.append(metrics)
            print(f"   ✓ Completed: {metrics.detected_frames}/{metrics.total_frames} frames detected")
        except Exception as e:
            print(f"   ✗ Error evaluating {detector.name}: {e}")
            continue
    
    if not all_metrics:
        print("❌ No models were successfully evaluated!")
        raise SystemExit(1)
    
    # Print summary
    print_summary(all_metrics)
    
    # Create visualization
    print(f"📈 Generating comparison visualization...")
    create_comparison_plot(all_metrics, args.out)
    
    print("\n✅ Comparison complete!")


if __name__ == "__main__":
    main()
