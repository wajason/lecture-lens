@echo off
cd /d "%~dp0"
pythonw live_caption.py %* >> last_run.log 2>&1
