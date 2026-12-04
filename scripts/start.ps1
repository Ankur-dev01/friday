# Start FRIDAY. Say "Hey Friday". Ctrl+Alt+F mutes the microphone. Ctrl+C quits.
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -m friday @args
