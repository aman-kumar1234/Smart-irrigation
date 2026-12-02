@echo off
cd /d "%~dp0"
python app.py
if errorlevel 1 (
  echo.
  echo Could not start Smart Irrigation. Check that Python and requirements.txt dependencies are installed.
  pause
)
