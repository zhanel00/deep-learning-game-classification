@echo off
rem Folders are found from this file's location (repo\tools), so the project can live anywhere.
set "ROOT=%~dp0..\.."
rem Start / resume ConvNeXt-T tuning. Finished runs are skipped. Progress: outputs\tuning\tune_log.txt and Trackio.
rem A minimised window "run_tune" appears - do NOT close it while training runs.
if exist "%ROOT%\outputs\tuning\PAUSE" del "%ROOT%\outputs\tuning\PAUSE"
start "run_tune" /min cmd /c ""%ROOT%\.venv\Scripts\python.exe" -u "%ROOT%\repo\scripts\3_train\run_tune.py" >> "%ROOT%\outputs\tuning\driver_stdout.txt" 2>&1"
echo Tuning resumed. Progress: outputs\tuning\tune_log.txt
timeout /t 5
