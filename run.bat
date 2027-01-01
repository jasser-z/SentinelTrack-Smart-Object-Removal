@echo off
cd /d "%~dp0"
if not exist data\env.txt call install.bat || exit /b 1
set /p DIR=<data\env.txt
if /i "%1"=="cpu" set SENTINEL_CPU=1
"%DIR%\Scripts\python.exe" main.py %*
