"""Streamlit GUI for AI Sports Performance Comparator.
"""
from __future__ import annotations

import os
import json
import glob
from datetime import datetime
from typing import List, Dict, Any

import streamlit as st
import numpy as np
import pandas as pd

from utils.video_utils import extract_keypoints
from pose_compare import aggregate_metrics
from scoring import compute_final_score, improvement_suggestions
from utils.visualization import angle_error_bar_chart

ROOT = os.path.dirname(__file__)
REF_DIR = os.path.join(ROOT, "reference_videos")

SPORT_TO_FILE = {
	"Sprint": "sprint.mp4",
	"Squat": "squat.mp4",
	"Jump": "jump.mp4",
	"Push-up": "pushup.mp4",
}


def get_test_results() -> List[Dict[str, Any]]:
	"""Load all test results from user_data directory."""
	result_dir = os.path.join(ROOT, "user_data")
	if not os.path.exists(result_dir):
		return []
	
	results = []
	for file_path in glob.glob(os.path.join(result_dir, "result_*.json")):
		try:
			with open(file_path, "r", encoding="utf-8") as f:
				data = json.load(f)
				results.append(data)
		except Exception:
			continue
	return results


def page_compare():
	st.subheader("Compare Performance")
	sport = st.selectbox("Select sport", list(SPORT_TO_FILE.keys()))
	ref_path = os.path.join(REF_DIR, SPORT_TO_FILE[sport])
	if not os.path.exists(ref_path):
		st.warning(f"Reference video not found: {ref_path}. Place the file to proceed.")
		return
	
	user_video = st.file_uploader("Upload your performance video (mp4)", type=["mp4", "mov", "avi"])
	if user_video is None:
		return
	
	# Save uploaded file temporarily
	tmp_path = os.path.join(ROOT, "user_upload_tmp.mp4")
	with open(tmp_path, "wb") as f:
		f.write(user_video.read())
	
	st.success("Video uploaded. Extracting poses and comparing...")
	with st.spinner("Processing videos with MediaPipe Pose..."):
		ref_kps, _ = extract_keypoints(ref_path, stride=2)
		usr_kps, _ = extract_keypoints(tmp_path, stride=2)
		if not ref_kps or not usr_kps:
			st.error("Unable to detect poses in one or both videos.")
			return
		posture_acc, timing_cons, smoothness, angle_errs = aggregate_metrics(ref_kps, usr_kps)
		final_score, subscores = compute_final_score(posture_acc, timing_cons, smoothness)
	
	st.header(f"Score: {final_score}/100")
	col1, col2, col3 = st.columns(3)
	col1.metric("Posture", f"{subscores['Posture Accuracy']}")
	col2.metric("Timing", f"{subscores['Timing Consistency']}")
	col3.metric("Smoothness", f"{subscores['Smoothness']}")
	
	st.pyplot(angle_error_bar_chart(angle_errs))
	sugs = improvement_suggestions(angle_errs)
	st.markdown("### Feedback")
	for s in sugs:
		st.write(f"- {s}")
	
	# Save session result
	result_dir = os.path.join(ROOT, "user_data")
	os.makedirs(result_dir, exist_ok=True)
	rec = {
		"sport": sport,
		"score": final_score,
		"posture_score": subscores['Posture Accuracy'],
		"timing_score": subscores['Timing Consistency'],
		"smoothness_score": subscores['Smoothness'],
		"timestamp": datetime.utcnow().isoformat() + "Z",
	}
	out_path = os.path.join(result_dir, f"result_{int(datetime.utcnow().timestamp())}.json")
	with open(out_path, "w", encoding="utf-8") as f:
		json.dump(rec, f)
	st.success(f"Result saved: {os.path.basename(out_path)}")


def page_test_history():
	st.subheader("Test History")
	
	# Show test results
	results = get_test_results()
	if not results:
		st.info("No test results found yet.")
		return
	
	# Convert to DataFrame for better display
	df = pd.DataFrame(results)
	if not df.empty:
		# Convert timestamp to datetime for sorting
		df['datetime'] = pd.to_datetime(df['timestamp'])
		df = df.sort_values('datetime', ascending=False)
		
		# Show summary statistics
		st.write("**Test Results Summary:**")
		col1, col2, col3 = st.columns(3)
		with col1:
			st.metric("Total Tests", len(df))
		with col2:
			st.metric("Average Score", f"{df['score'].mean():.1f}")
		with col3:
			st.metric("Best Score", f"{df['score'].max()}")
		
		# Show detailed results table
		st.write("**Detailed Results:**")
		display_df = df[['sport', 'score', 'posture_score', 'timing_score', 'smoothness_score', 'datetime']].copy()
		display_df['datetime'] = display_df['datetime'].dt.strftime('%Y-%m-%d %H:%M')
		display_df.columns = ['Sport', 'Total Score', 'Posture', 'Timing', 'Smoothness', 'Date/Time']
		st.dataframe(display_df, use_container_width=True)
		
		# Show score trends
		if len(df) > 1:
			st.write("**Score Trends:**")
			chart_data = df.set_index('datetime')['score']
			st.line_chart(chart_data)


def main():
	st.set_page_config(page_title="AI Sports Comparator", layout="wide")
	st.title("AI Sports Performance Comparator")
	st.sidebar.title("Navigation")
	page = st.sidebar.radio("Go to", ["Compare Performance", "Test History"])
	
	if page == "Compare Performance":
		page_compare()
	else:  # Test History
		page_test_history()


if __name__ == "__main__":
	main()