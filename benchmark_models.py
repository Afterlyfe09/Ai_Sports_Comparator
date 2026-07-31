import cv2
import time
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from pose_compare import _angle  # Import your existing angle logic

# Initialize Models
yolo_model = YOLO('yolov8n-pose.pt') # Use 'yolo11n-pose.pt' if updated
mp_pose = mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

def benchmark(video_path):
    cap = cv2.VideoCapture(video_path)
    
    yolo_times = []
    mp_times = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # --- YOLO Inference ---
        start = time.perf_counter()
        yolo_results = yolo_model(frame, verbose=False)[0]
        yolo_times.append(time.perf_counter() - start)
        
        # --- MediaPipe Inference ---
        start = time.perf_counter()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_results = mp_pose.process(frame_rgb)
        mp_times.append(time.perf_counter() - start)
        
        # --- Extract Left Knee Angle for comparison ---
        # YOLO Index: Hip(11), Knee(13), Ankle(15)
        # MediaPipe Index: Hip(23), Knee(25), Ankle(27)
        
        try:
            # YOLO Angle
            yk = yolo_results.keypoints.data[0].cpu().numpy()
            y_angle = _angle(yk[11][:2], yk[13][:2], yk[15][:2])
            
            # MediaPipe Angle
            mk = mp_results.pose_landmarks.landmark
            h, w, _ = frame.shape
            p1 = np.array([mk[23].x * w, mk[23].y * h])
            p2 = np.array([mk[25].x * w, mk[25].y * h])
            p3 = np.array([mk[27].x * w, mk[27].y * h])
            m_angle = _angle(p1, p2, p3)
            
            # Log jitter (difference in detection)
            diff = abs(y_angle - m_angle)
            cv2.putText(frame, f"Angle Diff: {diff:.1f} deg", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        except:
            pass

        cv2.imshow('Model Benchmark', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n--- Results for {video_path} ---")
    print(f"YOLO Avg Speed: {1/np.mean(yolo_times):.2f} FPS")
    print(f"MediaPipe Avg Speed: {1/np.mean(mp_times):.2f} FPS")

if __name__ == "__main__":
    benchmark("reference_videos/squat.mp4")