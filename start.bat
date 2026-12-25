@echo off
start "Back end" /D "%~dp0backend" cmd /k C:\tfenv\Scripts\python -m uvicorn main:app --port 8000
start "Front end" /D "%~dp0frontend" cmd /k npm run dev
timeout /t 15
start http://localhost:3000
