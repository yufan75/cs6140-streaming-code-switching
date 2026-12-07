@echo off
rem Live demo: double-click. Loads both models offline and opens http://127.0.0.1:7860
rem Needs project_update_2\checkpoints\<run>\best.pt and requirements_demo.txt installed.
cd /d "%~dp0.."
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set PYTHONIOENCODING=utf-8
python project_update_2\demo_app.py %*
pause
