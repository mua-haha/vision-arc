@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
call python app.py
pause
