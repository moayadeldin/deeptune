# V-JEPA 2 ViT-L + LoRA (rank 16) fine-tune on one official UCF101 split: the recipe behind the 97.4 % 3-split mean
# (split 1 97.94 %, split 2 96.92 %, split 3 97.35 %). Settings checked against the runs' saved cli_arguments.json.
#
#   .\docs\video-plan\experiments\ucf101-accuracy\run-lora.ps1 -Split 1 -Manifests D:\data\manifests\ucf101 -Out D:\runs
#
# -Manifests is the folder made by ..\ucf101-data\make_ucf101_manifests.py. Needs a CUDA GPU with bf16
# (8 GB was enough at batch 2); about 50 min per epoch on an RTX 5060 Laptop GPU, so about 5 h per split.
# The V-JEPA 2 weights download from Hugging Face on first use (set HF_HOME to put them on a roomy drive).
# -Resume continues an interrupted run from its last_checkpoint.pt; the recorded split 1 and split 2 runs
# were resumed this way after a decoder fix and a laptop restart, with the same settings.
param(
    [Parameter(Mandatory = $true)][ValidateSet(1, 2, 3)][int]$Split,
    [Parameter(Mandatory = $true)][string]$Manifests,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Resume = '',
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
if (-not $Python) { $Python = Join-Path $repo '.venv\Scripts\python.exe' }
$dev  = Join-Path $Manifests "split$Split\development.parquet"
$test = Join-Path $Manifests "split$Split\test.parquet"
foreach ($f in $dev, $test) { if (-not (Test-Path $f)) { throw "Missing manifest: $f" } }
$runOut = Join-Path $Out "ucf101-vjepa2-lora-split$Split"
$extra = @()
if ($Resume) { $extra = @('--resume', $Resume) }
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location $repo
& $Python -u deeptune.py --modality video `
  --df $dev --test_df $test --grouper group --seed 0 `
  --out $runOut --model_version vjepa2_vitl --use-peft --lora_rank 16 --num_classes 101 `
  --added_layers 1 `
  --num_frames 16 --batch_size 2 --grad_accum_steps 4 --precision bf16 --num_epochs 5 `
  --learning_rate 2e-4 --lr_scheduler cosine --warmup_epochs 0.5 --label_smoothing 0.1 --video_augment `
  --select_best --selection_metric val_accuracy --checkpoint_every 1 --test_clips 3 --num_workers 1 `
  @extra
exit $LASTEXITCODE
