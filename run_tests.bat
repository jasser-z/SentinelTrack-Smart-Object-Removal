@echo off
cd /d "%~dp0"
if not exist data\env.txt call install.bat || exit /b 1
set /p DIR=<data\env.txt
"%DIR%\Scripts\python.exe" -m unittest discover -s tests -v
