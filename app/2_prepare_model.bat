@echo off
REM STEP 2: copies your trained model (from the outputs folder) into model_bundle. No GPU needed.
call "%~dp0_activate.bat" || (pause & exit /b 1)
cd /d "%~dp0"
python export_for_app.py
pause
