@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
where py >nul 2>&1 && set "PY=py -3.11"
%PY% -c "import sys;assert (3,10)<=sys.version_info[:2]<=(3,12)" || goto fail
set "DIR=.cpu"
set "REQ=requirements.txt"
if /i "%1"=="cuda" (
set "DIR=.venv"
set "REQ=requirements-gpu.txt"
)
if not exist "%DIR%\Scripts\python.exe" %PY% -m venv "%DIR%" || goto fail
set "EXE=%DIR%\Scripts\python.exe"
where uv >nul 2>&1
if errorlevel 1 (
"%EXE%" -m pip install -r "%REQ%" || goto fail
) else (
uv pip install --python "%EXE%" -r "%REQ%" || goto fail
)
if not exist data mkdir data
"%EXE%" -c "from src.detection import Detector;import cv2;d=Detector();assert d.detect(cv2.VideoCapture('demo/atelier.mp4').read()[1]);print('OK',d.device)" || goto fail
echo %DIR%>data\env.txt
exit /b 0
:fail
echo Installation impossible. Verifier Python 3.11 x64, le reseau et les fichiers du projet.
exit /b 1
