"""
Root launcher for ML Studio Streamlit Application.
Directs execution to gui.app so users can run:
    streamlit run app.py
OR
    streamlit run gui/app.py
"""
import sys
import pathlib

# Ensure root directory is on sys.path
root_dir = pathlib.Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from gui.app import main

if __name__ == "__main__":
    main()
