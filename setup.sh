#!/usr/bin/env bash
# Third-party code (pinned commits) and pretrained checkpoints.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party checkpoints

# --- code ---
clone() {  # url dir commit
  [ -d "third_party/$2" ] || git clone -q "$1" "third_party/$2"
  git -C "third_party/$2" checkout -q "$3"
}
clone https://github.com/REAL-TSE/wesep-real-tse.git      wesep-real-tse      d9ed77d788e9bc8ca08d15854defe404e4593773
clone https://github.com/modelscope/ClearerVoice-Studio.git ClearerVoice-Studio 6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61

# --- MossFormer2_SS_16K (Apache-2.0): https://huggingface.co/alibabasglab/MossFormer2_SS_16K ---
mkdir -p checkpoints/MossFormer2_SS_16K
[ -f checkpoints/MossFormer2_SS_16K/last_best_checkpoint.pt ] || \
  curl -L -o checkpoints/MossFormer2_SS_16K/last_best_checkpoint.pt \
    https://huggingface.co/alibabasglab/MossFormer2_SS_16K/resolve/main/last_best_checkpoint.pt

# --- REAL-TSE (SLT 2026) BSRNN baselines (Apache-2.0), 4 models, ~1 GB zip ---
# https://drive.google.com/uc?export=download&id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC
if [ ! -f checkpoints/realtse/tfmap_context_causal_100/avg_model.pt ]; then
  gdown "https://drive.google.com/uc?id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC" -O checkpoints/realtse.zip
  mkdir -p checkpoints/realtse && unzip -q checkpoints/realtse.zip -d checkpoints/realtse && rm checkpoints/realtse.zip
fi
# --- PS4 (Apache-2.0), BSRNN + ECAPA-TDNN trained on real meetings, ~283 MB; model code = its inference.py ---
# https://huggingface.co/TaurenMountain/PS4 (pinned commit)
PS4=https://huggingface.co/TaurenMountain/PS4/resolve/8feb7a1b3da1264659f155c42bfb40a5be88d730
mkdir -p checkpoints/ps4
for f in inference.py checkpoint_epoch037.pt; do
  [ -f checkpoints/ps4/$f ] || curl -L -o checkpoints/ps4/$f $PS4/$f
done
echo "done"
