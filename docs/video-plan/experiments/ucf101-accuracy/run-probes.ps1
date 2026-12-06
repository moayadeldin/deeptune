param([string]$Lane)
# Accuracy push: train heads on the cached V-JEPA 2 / SigLIP features. Split = grouper study seed0 grouped split
# (train/val group-disjoint inside the official split-1 train list; test = official split-1 test, scored once per run).
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
# folder with the UCF101 manifests, feature caches and results (outside the repository)
$data = if ($env:DEEPTUNE_DATA) { $env:DEEPTUNE_DATA } else { Join-Path $repo 'data' }
Set-Location $repo
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$py = "$repo\.venv\Scripts\python.exe"
$sp = "$data\results\ucf101-grouper-leakage01\seed0\splits\grouped\data_splits_20261105_0527"
$res = "$data\results\ucf101-accuracy01"
$cache = "$data\cache"
$runs = @{
  'A' = @(
    @('vjepa-attn',   'vjepa2_vitl', 'attentive_probe', @('--num_epochs','20')),
    @('vjepa-linear', 'vjepa2_vitl', 'linear_probe',    @('--num_epochs','20'))
  )
  'B' = @(
    @('siglip-attn',   'siglip', 'attentive_probe', @('--num_epochs','20')),
    @('siglip-linear', 'siglip', 'linear_probe',    @('--num_epochs','20'))
  )
}
New-Item -ItemType Directory -Force $res | Out-Null
foreach ($r in $runs[$Lane]) {
  $name, $model, $head, $extra = $r
  $out = "$res\$name"
  $log = "$res\$name.log"
  "START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
  & $py -u train_feature_head.py --features "$cache\ucf101-split1-$model-bf16" --train_df "$sp\train_split.parquet" `
      --val_df "$sp\val_split.parquet" --test_df "$sp\test_split.parquet" --out $out --head $head --num_classes 101 `
      --fixed-seed @extra *>> $log
  "EXIT $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
}
