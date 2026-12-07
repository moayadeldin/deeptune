param([int]$Batch = 2, [int]$Rank = 16, [string]$Tag = 'a', [int]$Workers = 2)
# One-epoch LoRA fine-tune of V-JEPA 2 on 152 clips: measures GPU memory and speed before the real run.
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
# folder with the UCF101 manifests, feature caches and results (outside the repository)
$data = if ($env:DEEPTUNE_DATA) { $env:DEEPTUNE_DATA } else { Join-Path $repo 'data' }
Set-Location $repo
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$py = "$repo\.venv\Scripts\python.exe"
$t = "$data\tmp-accuracy"
$log = "$t\smoke-lora-$Tag.log"
$gpu = "$t\smoke-lora-$Tag-gpu.csv"
"START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
$job = Start-Job -ScriptBlock { param($f) while ($true) { nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | Out-File $f -Append -Encoding utf8; Start-Sleep 3 } } -ArgumentList $gpu
& $py -u deeptune.py --modality video --df "$t\smoke-dev.parquet" --test_df "$t\smoke-test.parquet" --grouper group `
    --out "$t\smoke-lora-$Tag" --model_version vjepa2_vitl --use-peft --lora_rank $Rank --num_classes 5 --num_frames 16 `
    --batch_size $Batch --grad_accum_steps 4 --precision bf16 --num_epochs 1 --learning_rate 1e-4 --num_workers $Workers `
    --report_boot 0 --no_error_model --fixed-seed *>> $log
"EXIT $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
Stop-Job $job; Remove-Job $job
