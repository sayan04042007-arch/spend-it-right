@echo off
cd /d "%~dp0"
echo Starting Spend It Right — Live2.ai Decision Studio on http://127.0.0.1:8000 ...
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start "" "http://127.0.0.1:8000""
".\.venv\Scripts\uvicorn.exe" spend_it_right.api:app --host 127.0.0.1 --port 8000
pause
