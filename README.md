# Slovak AI (70M) — From-Scratch Slovak LLM + Micro RAG Stack

Train a ~70.8M-parameter Llama-style Slovak language model from scratch on an **RTX 5060 Ti (16GB VRAM)**, export it to `Q4_K_M` / `Q8_0` GGUF, host it behind Caddy with live Slovak DuckDuckGo RAG on an **Oracle Cloud Always Free Micro** (`1 OCPU`, `1GB RAM`), and sync/backup everything safely back to your PC.

## Project Layout

- `train/`: Data streaming (`wikimedia/wikipedia` `20231101.sk` + `ivykopal/fineweb2-slovak`), 12,288-vocab byte-fallback BPE tokenizer, ~70M GQA Llama model, `bf16` pretraining, SFT (RAG `[1][2]`, `i/y` repair, summaries), and GGUF export.
- `web/`: Minimalist zero-dependency static PWA (`index.html`, `style.css`, `app.js`, `manifest.json`) served by Caddy (`0 MB` RAM overhead).
- `instance/`: FastAPI + Slovak suffix-aware BM25 compressor (`<=400` tokens), `systemd` units (`MemoryMax=300M` for `llama-server`, `150M` for gateway), Caddy snippet, and one-shot `setup_instance.sh` (Ubuntu & Oracle Linux).
- `sync/`: `.env.example`, deploy scripts (`deploy_to_instance.{ps1,sh}`), and safety backup scripts (`backup_from_instance.{ps1,sh}`).

---

## 1. PC Environment Setup (RTX 5060 Ti 16GB)

Create an isolated venv with `uv` (recommended) and install CUDA PyTorch + training dependencies:

```powershell
cd "$HOME\Desktop\slovak-ai"
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install -r train\requirements.txt
python train\model.py --verify
```

Expected output from `--verify`: `70,791,680 (70.79M)` unique parameters and clean forward/backward pass.

---

## 2. 5-Minute Smoke Test (End-to-End Check)

Verify data filtering, BPE tokenizer, `bf16` pretraining, NaN recovery/checkpointing, SFT, and GGUF export before running overnight:

```powershell
# 1) Stream 3,000 clean Slovak docs, train 12,288 BPE, write uint16 shards (~1 min)
python train\01_prepare_data.py --smoke-test

# 2) Run 200 bf16 pretraining steps + log 5 Slovak prompts to train/eval_samples.txt (~2 min)
python train\02_pretrain.py --smoke-test

# 3) Run 1-epoch SFT smoke test (RAG + i/y repair + summarization) (~1 min)
python train\03_sft.py --smoke-test --offline
```

Export GGUF in **WSL / Git Bash / Linux** (requires `llama.cpp` cloned & `llama-quantize` built):

```bash
git clone https://github.com/ggml-org/llama.cpp.git ./llama.cpp
cmake -B ./llama.cpp/build ./llama.cpp && cmake --build ./llama.cpp/build --target llama-quantize -j
bash train/04_export_gguf.sh
```

Outputs:
- `train/export/slovak-ai-q4_k_m.gguf` (~48 MB — recommended for 1 OCPU Micro)
- `train/export/slovak-ai-q8_0.gguf` (~75 MB)

---

## 3. Overnight Full Training (RTX 5060 Ti 16GB)

```powershell
# Prepare full Wikipedia SK + filtered FineWeb2-Slovak shards
python train\01_prepare_data.py

# Pretrain ~70.8M model (auto-resumes from train/checkpoints/ckpt_latest.pt)
python train\02_pretrain.py --max-steps 20000

# Supervised fine-tuning for [1][2] RAG citations, i/y repair, and summaries
python train\03_sft.py --num-examples 12000 --epochs 3
```

Then run `bash train/04_export_gguf.sh` to produce updated `Q4_K_M` and `Q8_0` GGUFs.

---

## 4. Deploy to Fresh Oracle Micro Instance (`micron-2`)

1. **Verify host fingerprint once interactively** (required on a fresh host):
   ```powershell
   ssh micron-2
   ```
   *(Accept the fingerprint, verify login, then `exit`.)*

2. **Create `sync/.env`**:
   ```powershell
   Copy-Item sync\.env.example sync\.env
   ```
   Default values match `micron-2` (`152.70.167.54`, `opc`, `~/.ssh/ssh-key-2026-12-01.key`).

3. **Open OCI Ingress Rules** in Oracle Cloud Console (VCN Security List / NSG): allow TCP ports `80` and `443` (`0.0.0.0/0`), and point DNS `ai.liljohnny.xyz` (`A` record) to `152.70.167.54`.

4. **One-command bootstrap + deploy** (installs 2GB swap, `vm.swappiness=10`, Caddy, `llama-server`, Python venv, systemd units, `web/`, `server/`, and `model.gguf`):
   ```powershell
   powershell -ExecutionPolicy Bypass -File sync\deploy_to_instance.ps1 -Bootstrap
   ```
   *(Or on Linux/WSL: `bash sync/deploy_to_instance.sh --bootstrap`.)*

   For fast frontend/gateway updates later without re-uploading the model:
   ```powershell
   powershell -ExecutionPolicy Bypass -File sync\deploy_to_instance.ps1 -SkipModel
   ```

---

## 5. PC Safety Sync & Daily Scheduled Backups

Pull a full safety mirror (`/opt/slovak-ai`, `/etc/caddy/`, `systemd` units, `journalctl` logs, and host configs) into `backups/latest/` and `backups/snapshots/<timestamp>/`:

```powershell
powershell -ExecutionPolicy Bypass -File sync\backup_from_instance.ps1
```

Register a daily automatic backup at `03:00`:
- **Windows Task Scheduler**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File sync\backup_from_instance.ps1 -InstallSchedule
  ```
- **Linux / WSL Cron**:
  ```bash
  bash sync/backup_from_instance.sh --install-cron
  ```
