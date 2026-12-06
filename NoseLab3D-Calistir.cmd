@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PROJECT_PY=.venv\py312\Scripts\python.exe"
set "REQUIREMENTS=backend\requirements-real.txt"
set "IMPORTS=fastapi, jsonschema, numpy, PIL, python_multipart, uvicorn, cv2, mediapipe, scipy, xatlas"
if /i "%~1"=="--test" (
    set "REQUIREMENTS=backend\requirements-test.txt"
    set "IMPORTS=%IMPORTS%, httpx2"
)

if exist "%PROJECT_PY%" goto dependencies
set "INSTALLED_PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%INSTALLED_PY%" set "INSTALLED_PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%INSTALLED_PY%" (
    "%INSTALLED_PY%" -m venv .venv\py312
) else (
    py -3.12 -m venv .venv\py312
)
if errorlevel 1 goto setup_failed

:dependencies
"%PROJECT_PY%" -c "import %IMPORTS%" >nul 2>&1
if errorlevel 1 (
    echo Proje paketleri kuruluyor...
    "%PROJECT_PY%" -m pip install -r "%REQUIREMENTS%"
    if errorlevel 1 goto setup_failed
)
if /i "%~1"=="--demo" goto editor
"%PROJECT_PY%" scripts\fetch_models.py
if errorlevel 1 goto setup_failed

:editor
if not exist "frontend\dist\app.js" (
    call npm.cmd --prefix frontend ci --no-audit --no-fund
    if errorlevel 1 goto setup_failed
    call npm.cmd --prefix frontend run build
    if errorlevel 1 goto setup_failed
)
if /i "%~1"=="--test" goto tests
if /i "%~1"=="--cpu" goto start_server
if /i "%~1"=="--demo" goto start_server
"%PROJECT_PY%" -c "from urllib.request import urlopen; assert b'<title>NoseLab 3D</title>' in urlopen('http://127.0.0.1:8000/', timeout=1).read()" >nul 2>&1
if not errorlevel 1 (
    start "" "http://127.0.0.1:8000/"
    exit /b 0
)
:start_server
set "NOSELAB_ADAPTER=backend.adapters.cpu_multiview"
if exist "weights\FLAME2023Open\flame2023_Open.pkl" if exist "weights\FLAME_masks\FLAME_masks.pkl" if exist "weights\mediapipe_landmark_embedding\mediapipe_landmark_embedding.npz" set "NOSELAB_ADAPTER=backend.adapters.flame_multiview"
if /i "%~1"=="--cpu" set "NOSELAB_ADAPTER=backend.adapters.cpu_multiview"
set "DEV_SYNTHETIC="
if /i "%~1"=="--demo" (
    set "DEV_SYNTHETIC=1"
    echo SENTETIK TEST. Ornek geometri kullanilir.
)
echo NoseLab 3D (RTX CUDA) baslatiliyor: http://127.0.0.1:8000/
echo Hazir olunca tarayici otomatik acilacak. Durdurmak icin Ctrl+C.
start "" /b "%PROJECT_PY%" -c "import time, webbrowser; from urllib.request import urlopen; exec('for _ in range(90):\n    try:\n        with urlopen(\'http://127.0.0.1:8000/api/health\', timeout=1) as response:\n            if response.status == 200:\n                webbrowser.open(\'http://127.0.0.1:8000/\')\n                break\n    except OSError:\n        time.sleep(0.5)')"
"%PROJECT_PY%" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
if errorlevel 1 goto launch_failed
exit /b 0

:tests
"%PROJECT_PY%" -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
call npm.cmd --prefix frontend test
exit /b %errorlevel%

:setup_failed
echo Kurulum tamamlanamadi. Python 3.12, Node.js ve yukaridaki hatayi kontrol edin.
goto failed

:launch_failed
echo Sunucu baslatilamadi. Yukaridaki hatayi kontrol edin.

:failed
if "%~1"=="" pause
exit /b 1
