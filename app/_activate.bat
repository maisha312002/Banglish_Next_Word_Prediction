@echo off
REM Finds Anaconda/Miniconda and activates the "banglish" environment (used by the numbered .bat files).
set "CONDA_BAT="
if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" set "CONDA_BAT=%USERPROFILE%\anaconda3\condabin\conda.bat"
if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" set "CONDA_BAT=%USERPROFILE%\miniconda3\condabin\conda.bat"
if exist "C:\ProgramData\anaconda3\condabin\conda.bat" set "CONDA_BAT=C:\ProgramData\anaconda3\condabin\conda.bat"
if exist "D:\miniconda3\condabin\conda.bat" set "CONDA_BAT=D:\miniconda3\condabin\conda.bat"
if "%CONDA_BAT%"=="" (
  echo Anaconda or Miniconda was not found on this PC. Install Miniconda first.
  exit /b 1
)
call "%CONDA_BAT%" activate
if "%~1"=="base" exit /b 0
call conda activate banglish 2>nul
if errorlevel 1 call conda activate D:\envs\banglish 2>nul
if errorlevel 1 (
  echo The "banglish" environment was not found. Run 1_setup_once.bat first.
  exit /b 1
)
exit /b 0
