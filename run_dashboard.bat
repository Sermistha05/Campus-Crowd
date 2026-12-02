@echo off
cd /d "%~dp0"
echo ========================================================
echo Starting Campus Crowd Density ^& Congestion Monitor
echo ========================================================
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app/streamlit_app.py --server.port 8501
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.port 8501
) else (
    python -m streamlit run app/streamlit_app.py --server.port 8501
)
pause
