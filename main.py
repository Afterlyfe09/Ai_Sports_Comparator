"""Main entry point for AI Sports Performance Comparator.

This module provides a CLI entry that launches the Streamlit app.
"""
from __future__ import annotations

import os
import sys


def run_gui() -> int:
	"""Launch the Streamlit GUI.

	Returns
	-------
	int
		Process return code from the Streamlit invocation.
	"""
	cmd = f"{sys.executable} -m streamlit run gui.py"
	return os.system(cmd)


if __name__ == "__main__":
	raise SystemExit(run_gui())


