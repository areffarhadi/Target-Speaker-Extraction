"""Model loaders. Every loader returns a function that works on 16 kHz mono float32 numpy arrays.

  mossformer2      : ClearerVoice MossFormer2_SS_16K, offline 2-speaker separation      run(mix) -> [spk1, spk2]
  tfmap_offline    : REAL-TSE baseline BSRNN TF-map + context (non-causal)               run(mix, enroll) -> target
  tfmap_causal     : REAL-TSE baseline BSRNN TF-map + context (causal, 32 ms window)     run(mix, enroll) -> target
  tse_ft           : fine-tuned causal TF-map TSE (train/train_ft.py --mode tse)         run(mix, enroll) -> target
  sep_s            : fine-tuned causal BSRNN, 3 outputs (train/train_ft.py --mode sep)  run(mix) -> [spkA, spkB, noise]
  ps4              : PS4 BSRNN + ECAPA-TDNN, trained on real meetings (non-causal)        run(mix, enroll) -> target

Paths: $TSE_ROOT (default: repository root) / third_party and / checkpoints, see setup.sh.
"""
import os, sys, types, importlib.util
from types import SimpleNamespace
import numpy as np, torch, yaml

ROOT = os.environ.get('TSE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIRD = os.path.join(ROOT, 'third_party')
CKPT = os.path.join(ROOT, 'checkpoints')
SR = 16000


def _wesep():
    """import wesep-real-tse without running wespeaker/__init__ (it pulls whisper / s3prl front-ends)"""
    if 'wespeaker' not in sys.modules:
        w = types.ModuleType('wespeaker')
        w.__path__ = [importlib.util.find_spec('wespeaker').submodule_search_locations[0]]
        sys.modules['wespeaker'] = w
    p = os.path.join(THIRD, 'wesep-real-tse')
    if p not in sys.path: sys.path.insert(0, p)
    from wesep.cli.extractor import disable_pretrained
    from wesep.models import get_model
    from wesep.modules.separator.bsrnn import BSRNN
    return disable_pretrained, get_model, BSRNN


def load_mossformer2(device='cuda'):
    sys.path.insert(0, os.path.join(THIRD, 'ClearerVoice-Studio', 'clearvoice'))
    from clearvoice.models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K
    m = MossFormer2_SS_16K(SimpleNamespace(encoder_embedding_dim=512, mossformer_sequence_dim=512,
                                           num_mossformer_layer=24, encoder_kernel_size=16, num_spks=2)).model
    ck = torch.load(os.path.join(CKPT, 'MossFormer2_SS_16K', 'last_best_checkpoint.pt'), map_location='cpu', weights_only=False)
    sd = {k.replace('module.', ''): v for k, v in ck.get('model', ck).items()}
    missing, _ = m.load_state_dict(sd, strict=False); assert not missing, missing[:5]
    m.to(device).eval()

    def run(x):
        rms_in = np.sqrt((x ** 2).mean())
        with torch.no_grad():
            outs = m(torch.from_numpy(x)[None].to(device))
        ys = [o[0, :len(x)].float().cpu().numpy() for o in outs]
        return [y / (np.sqrt((y ** 2).mean()) + 1e-9) * rms_in for y in ys]  # ClearerVoice output scaling
    return run


def _tse_model(model_dir, ckpt=None):
    disable_pretrained, get_model, _ = _wesep()
    cfg = disable_pretrained(yaml.safe_load(open(os.path.join(model_dir, 'config.yaml'))))
    m = get_model(cfg['model']['tse_model'])(cfg['model_args']['tse_model'])
    if ckpt is None:
        sd = torch.load(os.path.join(model_dir, 'avg_model.pt'), map_location='cpu', weights_only=False)['models'][0]
    else:
        sd = torch.load(ckpt, map_location='cpu', weights_only=False)['model']
    m.load_state_dict(sd)
    return m


def _tse_runner(m, device):
    m.to(device).eval()

    def run(mix, enroll):
        with torch.no_grad():
            y = m(torch.from_numpy(mix)[None].to(device), torch.from_numpy(enroll)[None].to(device))
        y = y[0] if isinstance(y, (list, tuple)) else y
        return y.reshape(-1)[:len(mix)].float().cpu().numpy()
    return run


def load_tfmap_offline(device='cuda'):
    return _tse_runner(_tse_model(os.path.join(CKPT, 'realtse', 'tfmap_context_100')), device)


def load_tfmap_causal(device='cuda'):
    return _tse_runner(_tse_model(os.path.join(CKPT, 'realtse', 'tfmap_context_causal_100')), device)


def load_tse_ft(ckpt, device='cuda'):
    return _tse_runner(_tse_model(os.path.join(CKPT, 'realtse', 'tfmap_context_causal_100'), ckpt), device)


def load_sep_s(ckpt, device='cuda'):
    _, _, BSRNN = _wesep()
    a = torch.load(ckpt, map_location='cpu', weights_only=False)
    m = BSRNN(sr=SR, win=512, stride=128, feature_dim=128, num_repeat=6, causal=True, nspk=3, spec_dim=2)
    m.load_state_dict(a['model']); m.to(device).eval()

    def run(mix):
        n = len(mix)  # zero-pad to a multiple of the hop: the separator returns floor(T / 128) hops
        x = torch.from_numpy(np.pad(mix, (0, (-n) % 128)))[None].to(device)
        with torch.no_grad():
            y = m(x)[:, :, :x.shape[-1]]
            y = y + (x[:, None] - y.sum(1, keepdim=True)) / 3  # mixture consistency (as in training)
        return [o[:n] for o in y[0].float().cpu().numpy()]
    return run


def load_ps4(device='cuda'):
    """PS4 (HF TaurenMountain/PS4, arXiv 2607.08111): model code is the inference.py shipped with the checkpoint."""
    d = os.path.join(CKPT, 'ps4')
    spec = importlib.util.spec_from_file_location('ps4_inference', os.path.join(d, 'inference.py'))
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    m = M.build_model(device)
    sd = torch.load(os.path.join(d, 'checkpoint_epoch037.pt'), map_location='cpu', weights_only=False)['model']
    missing, _ = m.load_state_dict(sd, strict=False); assert not missing, missing[:5]
    m.to(device).eval()

    def run(mix, enroll):  # inputs peak-normalised as in PS4's inference.py; output returned at the mixture level
        pm, pe = np.abs(mix).max() + 1e-9, np.abs(enroll).max() + 1e-9
        with torch.no_grad():
            y, _ = m(torch.from_numpy(mix / pm)[None].float().to(device), torch.from_numpy(enroll / pe)[None].float().to(device))
        return (y.reshape(-1)[:len(mix)].float().cpu().numpy() * pm).astype(np.float32)
    return run


LOADERS = {'mossformer2': load_mossformer2, 'tfmap_offline': load_tfmap_offline, 'tfmap_causal': load_tfmap_causal,
           'tse_ft': load_tse_ft, 'sep_s': load_sep_s, 'ps4': load_ps4}
NEEDS_ENROLL = {'tfmap_offline', 'tfmap_causal', 'tse_ft', 'ps4'}
NEEDS_CKPT = {'tse_ft', 'sep_s'}
