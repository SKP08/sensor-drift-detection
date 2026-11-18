@echo off
REM ---------------------------------------------------------------
REM  Connects this folder to github.com/SKP08/sensor-drift-detection
REM  Run it once by double-clicking. Safe: it does not delete files.
REM ---------------------------------------------------------------
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 (
  echo.
  echo  Git is NOT installed on this computer.
  echo  Install it from your Downloads folder: Git-2.55.0.3-64-bit.exe
  echo  ^(click Next through everything^), then double-click this file again.
  echo.
  pause
  exit /b 1
)

if exist ".git" (
  echo This folder is already connected to Git. Nothing to do.
  git remote -v
  pause
  exit /b 0
)

echo Connecting this folder to GitHub...
git init -b main
git config user.name "Shubh Patel"
git config user.email "SKP08@users.noreply.github.com"
git remote add origin https://github.com/SKP08/sensor-drift-detection.git
echo.
echo Downloading project history from GitHub (a login window may open once - sign in with GitHub)...
git fetch origin
git reset origin/main
git branch --set-upstream-to=origin/main main

echo.
echo ================== RESULT ==================
git log --oneline -3
echo.
git status --short
echo ============================================
echo.
echo If you see "Project setup: README, gitignore..." above, you are connected!
echo You can delete this .bat file afterwards.
pause
