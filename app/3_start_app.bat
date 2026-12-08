@echo off
REM STEP 3: starts the app. The browser opens at http://localhost:8000. Close this window to stop the app.
call "%~dp0_activate.bat" || (pause & exit /b 1)
cd /d "%~dp0backend"
python server.py
pause
