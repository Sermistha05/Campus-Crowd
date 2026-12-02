Set-Location -Path $PSScriptRoot
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "Starting Campus Crowd Density & Congestion Monitor..." -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

if (Test-Path ".venv\Scripts\streamlit.exe") {
    & ".venv\Scripts\streamlit.exe" run app/streamlit_app.py --server.port 8501
} elseif (Test-Path ".venv\Scripts\python.exe") {
    & ".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.port 8501
} else {
    python -m streamlit run app/streamlit_app.py --server.port 8501
}
