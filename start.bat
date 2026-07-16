@echo off
set "CONDA=D:\Users\Lenovo\miniconda3\Scripts\activate.bat"
set "ENV=yolo-arc"
set "BASE=D:\data\yolo"

if not exist "%CONDA%" (
    echo [ERROR] conda not found: %CONDA%
    pause
    exit /b 1
)

call "%CONDA%" %ENV%

echo ========================================
echo   YOLO Project Launcher
echo ========================================
echo.
echo  1. YOLO Realtime      (port 5000)
echo  2. YOLO Image Explorer(Streamlit 8501)
echo  3. Face Effects       (port 5002)
echo  4. Remove BG          (port 5003)
echo  5. Gesture Control    (port 5004)
echo  6. Fruit Ninja        (port 5001)
echo  7. RPS Cheat          (port 5005)
echo.
echo  0. Exit
echo ========================================
set /p choice="Select: "

if "%choice%"=="1" (
    start "YOLO Realtime" cmd /k "cd /d "%BASE%\yolo_realtime_detection" && python app.py"
)
if "%choice%"=="2" (
    start "YOLO Explorer" cmd /k "cd /d "%BASE%\yolo_image_explorer" && streamlit run app.py --server.port 8501"
)
if "%choice%"=="3" (
    start "Face Effects" cmd /k "cd /d "%BASE%\face_effects" && python app.py"
)
if "%choice%"=="4" (
    start "Remove BG" cmd /k "cd /d "%BASE%\web_removebg" && python app.py"
)
if "%choice%"=="5" (
    start "Gesture Control" cmd /k "cd /d "%BASE%\gesture_control" && python app.py"
)
if "%choice%"=="6" (
    start "Fruit Ninja" cmd /k "cd /d "%BASE%\fruit_ninja" && python app.py"
)
if "%choice%"=="7" (
    start "RPS Cheat" cmd /k "cd /d "%BASE%\rps_game" && python app.py"
)
if "%choice%"=="0" (
    exit /b
)
