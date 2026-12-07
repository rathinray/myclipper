@echo off
setlocal
cd /d "%~dp0"
title MyClipper

where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 - 3.13 is needed: https://www.python.org/downloads/
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment in .venv ...
  python -m venv .venv
  if errorlevel 1 ( pause & exit /b 1 )
)

echo Installing requirements (first run takes a few minutes) ...
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 ( pause & exit /b 1 )
rem YouTube changes often; keep yt-dlp current (ignored when offline)
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -U "yt-dlp[default]" >nul 2>nul

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo.
  echo FFmpeg was not found. Install it with:
  echo     winget install ffmpeg
  echo then close this window, open a new one and run run.bat again.
  pause
  exit /b 1
)

if not exist ".env" if exist ".env.example" copy ".env.example" ".env" >nul

rem app.py opens the browser itself, on the port it really uses (PORT in .env, default 5817)
".venv\Scripts\python.exe" app.py
pause
