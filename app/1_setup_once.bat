@echo off
REM STEP 1 (only once per PC): creates the Python environment and installs the packages. Needs internet.
call "%~dp0_activate.bat" base || (pause & exit /b 1)
echo Accepting the Anaconda channel terms of service...
call conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >nul 2>&1
call conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >nul 2>&1
call conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2 >nul 2>&1
call conda env list | findstr /C:"banglish" >nul
if errorlevel 1 (
  echo Creating the "banglish" environment...
  call conda create -n banglish python=3.11 -y
)
call "%~dp0_activate.bat" || (pause & exit /b 1)
python -m pip install torch transformers pandas numpy openpyxl fastapi uvicorn
echo.
echo Setup finished. Now run 2_prepare_model.bat
pause
