@echo off
rem Folders are found from this file's location (repo\tools), so the project can live anywhere.
set "ROOT=%~dp0..\.."
rem Trackio dashboard for all training runs (local only, nothing is uploaded).
rem Opens the browser by itself; close this window to stop the dashboard.
rem Groups: pretrained / scratch (chosen lr, 3 seeds), lr_search (the other lr), clip, pilot, convnext_tuning.
set GRADIO_ANALYTICS_ENABLED=False
set HF_HUB_DISABLE_TELEMETRY=1
"%ROOT%\.venv\Scripts\trackio.exe" show --project dssc5113-game-cls
pause
