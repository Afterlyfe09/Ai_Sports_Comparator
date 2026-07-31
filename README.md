# AI Sports Performance Comparator

Compare a user's sports performance video against a trained athlete reference using face-based login, pose estimation with MediaPipe, and a weighted scoring algorithm. Streamlit provides the UI.

## Features
- Face enrollment and verification using `face_recognition`
- Pose keypoint extraction via MediaPipe Pose
- Joint-angle, timing, and smoothness comparison
- Weighted scoring: posture (60%), timing (30%), smoothness (10%)
- Streamlit UI with sport selection and results visualization

## Project Structure
```
ai_sports_comparator/
├── main.py                 # CLI/launcher
├── gui.py                  # Streamlit UI
├── face_login.py           # Face recognition login
├── pose_compare.py         # Pose comparison logic
├── scoring.py              # Scoring algorithm
├── utils/
│   ├── video_utils.py      # Video I/O, pose extraction, sync
│   └── visualization.py    # Charts and overlays
├── reference_videos/       # Athlete videos per sport
├── user_data/              # Enrollments and session results
├── requirements.txt
└── README.md
```

## Quickstart
1. Create a virtual environment (recommended)
2. Install dependencies
3. Run the app

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run gui.py
```

On first run, enroll your face. Then select a sport and upload your performance video.

## Reference Videos
Place example athlete videos under `reference_videos/` using these filenames:
- `sprint.mp4`
- `squat.mp4`
- `jump.mp4`
- `pushup.mp4`

## Notes
- This is an MVP. Accuracy depends on video quality, framing, and lighting.
- For privacy, face encodings are saved locally in `user_data/`.




