# df-analyze on the UCF101 split-1 embedding export, fitted on the train file and scored on the test file
# (the recorded run: holdout accuracy lr 93.0 %, kNN 91.6 %, LightGBM 89.6 %, dummy 0.8 %).
#
#   .\docs\video-plan\experiments\ucf101-dfanalyze\run-dfanalyze.ps1 -DfAnalyze C:\src\df-analyze -Export D:\runs\dfa\export -Out D:\runs\dfa\result
#
# -Export is the folder written by export_embeddings.py (dfanalyze_train.csv, dfanalyze_test.csv).
# -DfAnalyze is a clone of github.com/stfxecutables/df-analyze with its own .venv (it is not a DeepTune dependency).
# CPU only, about 6 h with 4 workers. Thread caps keep it light enough to run next to a GPU job.
param(
    [Parameter(Mandatory = $true)][string]$DfAnalyze,
    [Parameter(Mandatory = $true)][string]$Export,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$Workers = 4
)
$ErrorActionPreference = 'Stop'
$py = Join-Path $DfAnalyze '.venv\Scripts\python.exe'
foreach ($f in $py, (Join-Path $Export 'dfanalyze_train.csv'), (Join-Path $Export 'dfanalyze_test.csv')) {
    if (-not (Test-Path $f)) { throw "Missing: $f" }
}
$env:LOKY_MAX_CPU_COUNT = "$Workers"
$env:OMP_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location $DfAnalyze
& $py -u df-analyze.py `
  --df-train (Join-Path $Export 'dfanalyze_train.csv') --df-tests (Join-Path $Export 'dfanalyze_test.csv') `
  --target target --mode classify --classifiers lgbm lr knn dummy `
  --embed-select none linear --grouper group --htune-trials 20 --adaptive-error `
  --outdir $Out
exit $LASTEXITCODE
