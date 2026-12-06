# Waits for the V-JEPA 2 extraction (python PID passed in) to exit, then resumes the SigLIP extraction.
param([int]$WaitPid)
while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 60 }
& "$PSScriptRoot\run-extract.ps1" -Model siglip -Frames 8 -Stride 64 -Tokens none -Batch 8
