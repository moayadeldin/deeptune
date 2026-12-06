param([string]$Model, [int]$Frames, [int]$Stride, [string]$Tokens, [int]$Batch)
# Full UCF101 (13,320 videos) feature extraction for the accuracy push; resumable: re-run skips finished videos.
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
# folder with the UCF101 manifests, feature caches and results (outside the repository)
$data = if ($env:DEEPTUNE_DATA) { $env:DEEPTUNE_DATA } else { Join-Path $repo 'data' }
Set-Location $repo
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$py = "$repo\.venv\Scripts\python.exe"
$out = "$data\cache\ucf101-split1-$Model-bf16"
$log = "$data\tmp-accuracy\extract-$Model.log"
"START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
& $py -u extract_features.py --data "$data\tmp-accuracy\split1-all.parquet" --out $out `
    --model_version $Model --snippet_frames $Frames --snippet_stride $Stride --cache_tokens $Tokens `
    --batch_size $Batch --precision bf16 *>> $log
"EXIT $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
