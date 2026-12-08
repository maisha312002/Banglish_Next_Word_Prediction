@echo off
REM STEP 4 (optional): makes a public https link to the running app, to share with others.
REM Keep 3_start_app.bat running in its own window while you share. Close this window to stop sharing.
cd /d "%~dp0"
if not exist cloudflared.exe (
  echo Downloading cloudflared ^(one time, about 50 MB^)...
  curl -L -o cloudflared.exe https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe
)
if not exist cloudflared.exe (
  echo Download failed. Check the internet connection and try again.
  pause
  exit /b 1
)
echo.
echo ============================================================================
echo  Wait about 10 seconds. Your share link appears below, in a box like:
echo      https://something-something.trycloudflare.com
echo  Send that link to your supervisor. It works while this window AND the
echo  app window (3_start_app.bat) are open and the PC is on.
echo ============================================================================
echo.
cloudflared.exe tunnel --url http://localhost:8000
pause
