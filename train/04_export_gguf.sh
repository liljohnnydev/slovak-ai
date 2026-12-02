#!/usr/bin/env bash
set -euo pipefail

# Export trained Slovak-AI checkpoint to HuggingFace format, F16 GGUF, Q8_0, and Q4_K_M.
# Usage: bash train/04_export_gguf.sh [path/to/ckpt.pt]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

CKPT_PATH="${1:-}"
if [[ -z "$CKPT_PATH" ]]; then
  if [[ -f "train/checkpoints/ckpt_sft_latest.pt" ]]; then
    CKPT_PATH="train/checkpoints/ckpt_sft_latest.pt"
  elif [[ -f "train/checkpoints/ckpt_latest.pt" ]]; then
    CKPT_PATH="train/checkpoints/ckpt_latest.pt"
  else
    echo "ERROR: No checkpoint found in train/checkpoints/. Run 02_pretrain.py / 03_sft.py first." >&2
    exit 1
  fi
fi

TOKENIZER_DIR="${TOKENIZER_DIR:-train/tokenizer}"
EXPORT_DIR="${EXPORT_DIR:-train/export}"
HF_DIR="$EXPORT_DIR/hf_model"
F16_GGUF="$EXPORT_DIR/slovak-ai-f16.gguf"
Q8_GGUF="$EXPORT_DIR/slovak-ai-q8_0.gguf"
Q4_GGUF="$EXPORT_DIR/slovak-ai-q4_k_m.gguf"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
fi

# Locate llama.cpp repository (override with LLAMA_CPP_DIR=/path/to/llama.cpp)
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
for candidate in "$LLAMA_CPP_DIR" "$PROJECT_ROOT/llama.cpp" "$HOME/llama.cpp" "/opt/llama.cpp"; do
  if [[ -n "$candidate" && -f "$candidate/convert_hf_to_gguf.py" ]]; then
    LLAMA_CPP_DIR="$candidate"
    break
  fi
done

if [[ -z "$LLAMA_CPP_DIR" ]]; then
  echo "llama.cpp not found. Clone & build it once:"
  echo "  git clone https://github.com/ggml-org/llama.cpp.git \"$PROJECT_ROOT/llama.cpp\""
  echo "  cmake -B \"$PROJECT_ROOT/llama.cpp/build\" \"$PROJECT_ROOT/llama.cpp\" && cmake --build \"$PROJECT_ROOT/llama.cpp/build\" --target llama-quantize -j"
  exit 1
fi

# Locate llama-quantize binary across Linux, macOS, and Windows Git Bash layouts
QUANT_BIN="${QUANT_BIN:-}"
for bin_cand in \
  "$(command -v llama-quantize 2>/dev/null || true)" \
  "$LLAMA_CPP_DIR/build/bin/llama-quantize" \
  "$LLAMA_CPP_DIR/build/bin/Release/llama-quantize.exe" \
  "$LLAMA_CPP_DIR/build/bin/llama-quantize.exe"; do
  if [[ -n "$bin_cand" && -x "$bin_cand" ]]; then
    QUANT_BIN="$bin_cand"
    break
  fi
done

if [[ -z "$QUANT_BIN" ]]; then
  echo "ERROR: llama-quantize binary not found inside $LLAMA_CPP_DIR/build/bin." >&2
  echo "Build it with: cmake -B \"$LLAMA_CPP_DIR/build\" \"$LLAMA_CPP_DIR\" && cmake --build \"$LLAMA_CPP_DIR/build\" --target llama-quantize -j" >&2
  exit 1
fi

echo "[1/4] Exporting PyTorch checkpoint ($CKPT_PATH) -> HF format ($HF_DIR)..."
mkdir -p "$EXPORT_DIR"
"$PYTHON_BIN" train/model.py --export-hf --ckpt "$CKPT_PATH" --out-dir "$HF_DIR" --tokenizer-dir "$TOKENIZER_DIR"

echo "[2/4] Converting HF directory -> F16 GGUF ($F16_GGUF)..."
"$PYTHON_BIN" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$HF_DIR" --outfile "$F16_GGUF" --outtype f16

echo "[3/4] Quantizing -> Q8_0 ($Q8_GGUF)..."
"$QUANT_BIN" "$F16_GGUF" "$Q8_GGUF" Q8_0

echo "[4/4] Quantizing -> Q4_K_M ($Q4_GGUF)..."
"$QUANT_BIN" "$F16_GGUF" "$Q4_GGUF" Q4_K_M

echo ""
echo "Export complete:"
ls -lh "$F16_GGUF" "$Q8_GGUF" "$Q4_GGUF"
echo "Deploy Q4_K_M (recommended for 1 OCPU Micro) or Q8_0 using sync/deploy_to_instance."
