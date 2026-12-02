$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
Set-Location "C:\Users\PC\Desktop\slovak-ai"
$py = ".\.venv\Scripts\python.exe"

Write-Host "=== [1/3] Preparing full Slovak Wikipedia + FineWeb2 shards ==="
& $py -u train\01_prepare_data.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [2/3] Pretraining 70.8M Slovak Llama (bf16, 8000 steps) ==="
& $py -u train\02_pretrain.py --no-resume --max-steps 8000
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [3/3] SFT Fine-tuning (RAG + i/y repair + summarization) ==="
& $py -u train\03_sft.py --num-examples 12000 --epochs 3
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== TRAINING_PIPELINE_COMPLETE ==="
