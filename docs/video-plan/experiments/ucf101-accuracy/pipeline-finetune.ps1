# One process at a time (this PC runs out of commit memory with 3+ torch processes):
# 1. wait for the split-3 head runs; 2. score splits 2 and 3; 3. LoRA smoke test alone (1 worker);
# 4. if the smoke test exits 0 with a test score, the full V-JEPA 2 LoRA fine-tune on split 1.
$ErrorActionPreference = 'Continue'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
# folder with the UCF101 manifests, feature caches and results (outside the repository)
$data = if ($env:DEEPTUNE_DATA) { $env:DEEPTUNE_DATA } else { Join-Path $repo 'data' }
Set-Location $repo
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$py = "$repo\.venv\Scripts\python.exe"
$t = "$data\tmp-accuracy"
$plog = "$t\pipeline.log"
function Say($m) { "$(Get-Date -Format s) $m" | Out-File $plog -Append -Encoding utf8 }

Say 'pipeline start; waiting for split-3 head runs'
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train_feature_head' }) { Start-Sleep 20 }
Say 'split-3 heads done'

foreach ($s in 2, 3) {
  $sp = (Get-ChildItem "$data\results\ucf101-accuracy-splits\split$s" -Directory -Filter 'data_splits_*' | Select-Object -Last 1).FullName
  & $py "$PSScriptRoot\score_accuracy.py" "$data\results\ucf101-accuracy-split$s" $sp *> "$t\score-split$s.log"
  Say "scored split $s exit $LASTEXITCODE"
}

& "$PSScriptRoot\smoke-lora.ps1" -Batch 2 -Tag b -Workers 1
$smoke = (Get-Content "$t\smoke-lora-b.log" -Raw) -replace "`0", ""
if ($smoke -notmatch 'EXIT 0') { Say 'smoke b FAILED: full fine-tune NOT started'; exit 1 }
Say 'smoke b passed; starting full fine-tune'

$out = "$data\results\ucf101-vjepa2-lora01"
$log = "$t\finetune-vjepa2-lora01.log"
"START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
& $py -u deeptune.py --modality video `
    --df "$data\manifests\ucf101\split1\development.parquet" `
    --test_df "$data\manifests\ucf101\split1\test.parquet" --grouper group --seed 0 `
    --out $out --model_version vjepa2_vitl --use-peft --lora_rank 16 --num_classes 101 --num_frames 16 `
    --batch_size 2 --grad_accum_steps 4 --precision bf16 --num_epochs 5 --learning_rate 2e-4 `
    --lr_scheduler cosine --warmup_epochs 0.5 --label_smoothing 0.1 --video_augment `
    --select_best --selection_metric val_accuracy --checkpoint_every 1 --test_clips 3 --num_workers 1 *>> $log
"EXIT $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
Say "fine-tune exit $LASTEXITCODE"
