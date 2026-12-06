# Target Speaker Extraction

Speech separation and target-speaker extraction (TSE) for voice agents: separate the speakers from each other and from background noise and music, then keep the target speaker. 16 kHz, single channel, multilingual (18 test languages).

The repository keeps four model versions with their inference code, training code, and pretrained checkpoint addresses:

| # | Model | Type | Input | Built-in delay | Params |
|---|---|---|---|---|---|
| 1 | **MossFormer2_SS_16K** | 2-speaker separation + speaker-verification pick | mixture (+ enrollment for picking) | whole utterance (offline) | 55.7 M |
| 2 | **BSRNN TF-map + context, offline** (REAL-TSE baseline `tfmap_context_100`) | TSE | mixture + enrollment | whole utterance (offline) | 29.8 M |
| 3 | **BSRNN TF-map + context, causal** (REAL-TSE baseline `tfmap_context_causal_100`) | TSE, streaming-capable | mixture + enrollment | 32 ms (STFT 512 / hop 128) | 27.2 M |
| 4 | **PS4** (BSRNN + ECAPA-TDNN, arXiv 2607.08111) | TSE, trained on real meeting recordings | mixture + enrollment | whole utterance (offline) | |

Fine-tuned versions of model 3 (training code in `train/`):

| Name | What it is | Status |
|---|---|---|
| `tse_ft` | Model 3 fine-tuned on multilingual noisy and reverberant mixtures, with target-absent training | done, 60k steps. Test set (1,800 mixtures, 16 kHz / telephone): SI-SDRi 7.5 / 3.7 dB (model 3: 6.3 / 1.8), Whisper WER/CER 35.8 / 55.9 % (model 3: 43.2 / 63.2), absent target rejected 41 / 7 % (model 3: 1 / 1) |
| `sep_s` | Model 3's separator turned into a causal 3-output separator (speaker A, speaker B, noise), PIT + mixture consistency | done, 60k steps. With a speaker-verification pick between the two speaker outputs: SI-SDRi 4.0 / −0.3 dB (16 kHz / telephone), wrong speaker 20 / 42 %; two-speaker separation is still weak (4.3 dB on clean 2-speaker mixtures, MossFormer2 18.0) |

## Pretrained checkpoints

| Model | Checkpoint | License |
|---|---|---|
| MossFormer2_SS_16K | https://huggingface.co/alibabasglab/MossFormer2_SS_16K (`last_best_checkpoint.pt`) | Apache-2.0 |
| REAL-TSE BSRNN baselines (4 models: `spk_emb_100`, `spk_emb_causal_100`, `tfmap_context_100`, `tfmap_context_causal_100`) | https://drive.google.com/uc?export=download&id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC | Apache-2.0 (the ECAPA-TDNN speaker encoder weights follow the WeSpeaker license) |
| PS4 | https://huggingface.co/TaurenMountain/PS4 (`checkpoint_epoch037.pt`, `inference.py`, commit 8feb7a1) | Apache-2.0 |
| Fine-tuned `tse_ft`, `sep_s` | not uploaded; available on request (local: `exp/s1_tse_bsrnn_causal/best.pt`, `exp/s1_sep_bsrnn_causal/best.pt`) | |

`setup.sh` clones the third-party code at pinned commits and downloads all checkpoints into `checkpoints/`:

```
checkpoints/
├── MossFormer2_SS_16K/last_best_checkpoint.pt
├── ps4/{checkpoint_epoch037.pt, inference.py}
└── realtse/{spk_emb_100, spk_emb_causal_100, tfmap_context_100, tfmap_context_causal_100}/{avg_model.pt, config.yaml}
third_party/
├── wesep-real-tse        (REAL-TSE/wesep-real-tse @ d9ed77d)
└── ClearerVoice-Studio   (modelscope/ClearerVoice-Studio @ 6b3774d)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install "numpy>=2.0.2,<2.3"   # the wespeaker install pins an older numpy
bash setup.sh
```

## Inference

```bash
# TSE models (enrollment = a few seconds of the target speaker alone)
python infer.py --model tfmap_causal  --mix mix.wav --enroll enroll.wav --out out/
python infer.py --model tfmap_offline --mix mix.wav --enroll enroll.wav --out out/
python infer.py --model ps4           --mix mix.wav --enroll enroll.wav --out out/

# separation: writes spk1.wav, spk2.wav; with --enroll also target.wav (output closest to the enrollment)
python infer.py --model mossformer2 --mix mix.wav --enroll enroll.wav --out out/

# fine-tuned models
python infer.py --model tse_ft --ckpt exp/s1_tse_bsrnn_causal/best.pt --mix mix.wav --enroll enroll.wav --out out/
python infer.py --model sep_s  --ckpt exp/s1_sep_bsrnn_causal/best.pt --mix mix.wav --enroll enroll.wav --out out/
```

Inputs are converted to 16 kHz mono. Target picking (`tse/picker.py`) uses the AGIGO-ASV samresnet34 ONNX embedder (`AGIGO_ASV_PATH`, accept threshold 0.45); any embedder can be plugged in with `set_embedder()`.

Python API:

```python
from tse.models import load_tfmap_causal, load_mossformer2
tse = load_tfmap_causal('cuda');  target = tse(mix_16k, enroll_16k)
sep = load_mossformer2('cuda');   spk1, spk2 = sep(mix_16k)
```

## Training (fine-tuning)

`train/train_ft.py` fine-tunes the causal REAL-TSE checkpoint (model 3) in two modes:

| Mode | Model | Loss |
|---|---|---|
| `--mode tse` | full TSE model (BSRNN + ECAPA-TDNN context + TF-map); speaker encoder lr 2e-5, rest 2e-4 | thresholded SNR (30 dB); silence-energy loss when the enrollment speaker is absent (10 % of samples) |
| `--mode sep` | causal BSRNN with 3 outputs; band-split / separator / masker initialised from model 3 (TF-map input channel dropped, mask head copied to the 3 outputs) | PIT thresholded SNR over the 2 speaker outputs + 0.5 × noise-stem loss; mixture consistency |

```bash
export TSE_MANIFESTS=data/manifests
python train/train_ft.py --mode tse --exp exp/s1_tse_bsrnn_causal --steps 60000 --bs 8 --seg 4
python train/train_ft.py --mode sep --exp exp/s1_sep_bsrnn_causal --steps 60000 --bs 8 --seg 4
```

Runs resume from `exp/<name>/last.pt`; the best validation checkpoint is `best.pt`. Gradient checkpointing is used per BSRNN block (about 9 GB per run at batch 8 × 4 s).

Mixtures are generated on the fly by `train/sep_data.py`:

- 1 or 2 speakers (2 with p = 0.75), partial overlap, SIR ±6 dB
- reverberation with p = 0.5 (simulated RIRs); targets are direct path + 50 ms early reflections
- noise or music with p = 0.85, SNR −5 to 20 dB; mixture level −35 to −15 dBFS
- languages sampled with p(lang) ∝ hours^0.3
- TSE targets and enrollments come from corpora with real speaker labels (LibriSpeech, VoxCeleb2, TidyVoiceX train); the enrollment is a different utterance of the target speaker

Manifests (tab-separated, 16 kHz mono audio):

| File | Columns |
|---|---|
| `speech_train.tsv` | `path corpus lang speaker session dur` |
| `noise_train.tsv` | `path corpus dur` |
| `rir_train.tsv` | `path room` |

MossFormer2 is used as released. Its training recipe is in ClearerVoice-Studio (`train/speech_separation`), and it is the planned offline teacher for pseudo-labelling real recordings.

## Results

### Multilingual test set (1,800 mixtures, 18 languages, held-out speakers, noises and real RIRs), SI-SDRi in dB

| Model | 2 spk clean | 2 spk + noise | 2 spk + noise + reverb | 1 spk + noise | Correct pick |
|---|---|---|---|---|---|
| MossFormer2 + speaker pick | 18.3 | 16.6 | 12.7 | 10.5 | 95–99 % |
| ConvTasNet (Libri2Mix) + speaker pick, reference | 12.0 | 9.4 | 2.8 | 5.5 | |

Libri2Mix test (min, 16 kHz), SI-SDRi clean / noisy: MossFormer2 20.0 / 16.4, ConvTasNet 14.1 / 12.6.

### 10 English and Persian mixtures, target SI-SDRi in dB (scored at 8 kHz)

| Model | 1 spk + noise | 2 spk clean | 2 spk + noise | 2 spk + noise + reverb | All | English | Persian |
|---|---|---|---|---|---|---|---|
| MossFormer2 + speaker pick | 8.4 | 19.1 | 14.6 | 0.6 | 8.7 | 16.0 | 1.4 |
| BSRNN TF-map, offline | 1.3 | 17.5 | 1.7 | 6.1 | 6.6 | 7.2 | 5.9 |
| BSRNN TF-map, causal | −0.3 | 15.2 | −10.9 | 5.5 | 3.0 | 0.8 | 5.1 |
| PS4 | −3.9 | 3.6 | −2.4 | 4.6 | 1.3 | 1.5 | 1.0 |

PS4 was trained without a signal-level loss (Whisper transcription, speaker ranking, VAD and DNSMOS losses on real meetings). It keeps the target speaker best of all systems (ASV cosine to the enrollment 0.57, vs 0.55 for MossFormer2 and 0.50 for TF-map offline), but its output is not waveform-faithful, so SI-SDR undervalues it.

MossFormer2 separates well even in the reverberant cases; its low reverb score comes from the speaker pick choosing the wrong output on some mixtures.

### Processing time (RTF = processing time / audio length)

| Model | GPU, 4 s audio | GPU, 10 s audio | CPU 8 threads, 4 s audio |
|---|---|---|---|
| MossFormer2 | 817 ms (0.20) | 1.26 s (0.13) | 7.8 s (1.96) |
| BSRNN TF-map, offline | 145 ms (0.036) | 326 ms (0.033) | 0.98 s (0.25) |
| BSRNN TF-map, causal | 154 ms (0.039) | 309 ms (0.031) | 0.79 s (0.20) |

Measured on an RTX 6000 Ada shared with other jobs, so the GPU figures are upper bounds.

## Evaluation

`scripts/eval_separation.py` scores separation systems on a test folder with `mix/ s1/ s2/ noise/ enr/` and `meta.csv`: PIT SI-SDR / SI-SDRi, BSS-eval SDR, PESQ-WB, eSTOI, and speaker-pick accuracy.

```bash
python scripts/eval_separation.py --root data/test/mlsep_v0 --systems mixture,oracle,mossformer2 --out results/mlsep
CKPT_SEP_S=exp/s1_sep_bsrnn_causal/best.pt python scripts/eval_separation.py --root data/test/mlsep_v0 --systems sep_s --out results/mlsep
```

## Acknowledgements

- REAL-TSE challenge and toolkit: https://github.com/REAL-TSE/wesep-real-tse, https://real-tse.github.io/challenge/
- ClearerVoice-Studio (MossFormer2): https://github.com/modelscope/ClearerVoice-Studio
- WeSpeaker: https://github.com/wenet-e2e/wespeaker
- PS4: https://huggingface.co/TaurenMountain/PS4, https://github.com/TaurenMountain/real-t
