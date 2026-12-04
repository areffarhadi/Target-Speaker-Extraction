"""S1 fine-tuning from the REAL-TSE causal BSRNN (tfmap_context_causal_100, Apache-2.0).

--mode tse : option 1, target-speaker extraction with enrollment (full TSE_BSRNN_SPK model, causal).
--mode sep : option 2, AGIGO-SEP-S: causal BSRNN, 3 outputs (speaker A, speaker B, noise stem), PIT over the
             two speaker outputs, mixture consistency. Separator / band-split / masker initialised from the same
             checkpoint (TF-map input channel dropped, mask head copied to the 3 outputs + small noise).
Loss: thresholded negative SNR (30 dB soft threshold). Silent references (absent target, missing 2nd speaker,
no noise) use the output energy relative to the mixture, so the model learns to output silence.
Data: train/sep_data.py on-the-fly mixing (manifests in $TSE_MANIFESTS, default data/manifests). Single GPU (set CUDA_VISIBLE_DEVICES; PCI_BUS_ID order).
"""
import os, sys, time, math, argparse, json, types, importlib.util
import numpy as np, torch, yaml

P = os.environ.get('TSE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sep_data import Pool, MixGen, collate

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['tse', 'sep'], required=True)
ap.add_argument('--exp', required=True)
ap.add_argument('--init', default=os.path.join(P, 'checkpoints/realtse/tfmap_context_causal_100'))
ap.add_argument('--steps', type=int, default=120000)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--seg', type=float, default=4.0)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--lr_spk', type=float, default=2e-5, help='lr of the speaker encoder (tse)')
ap.add_argument('--warmup', type=int, default=1000)
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--val_every', type=int, default=2000)
ap.add_argument('--n_val', type=int, default=256)
ap.add_argument('--max_steps_run', type=int, default=0, help='stop after this many steps in this run (smoke test)')
a = ap.parse_args()
os.makedirs(a.exp, exist_ok=True)
dev = torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
log = open(os.path.join(a.exp, 'train.log'), 'a')
def say(*s):
    m = ' '.join(map(str, s)); print(m, flush=True); log.write(m + '\n'); log.flush()

# ---------------- model ----------------
if 'wespeaker' not in sys.modules:
    w = types.ModuleType('wespeaker'); w.__path__ = [importlib.util.find_spec('wespeaker').submodule_search_locations[0]]
    sys.modules['wespeaker'] = w
sys.path.insert(0, os.path.join(P, 'third_party/wesep-real-tse'))
from wesep.cli.extractor import disable_pretrained
from wesep.models import get_model
from wesep.modules.separator.bsrnn import BSRNN

import wesep.modules.separator.bsrnn as _bs
from torch.utils.checkpoint import checkpoint as _ckpt
def _sep_fwd(self, x):  # BSRNN separator with per-block gradient checkpointing (memory: GPU 2 is shared)
    B = x.shape[0]; x = x.view(B, self.nband * self.feature_dim, -1)
    for blk in self.separation:
        x = _ckpt(blk, x, use_reentrant=False) if (self.training and torch.is_grad_enabled()) else blk(x)
    return x.view(B, self.nband, self.feature_dim, -1)
_bs.BSRNN_Separator.forward = _sep_fwd

cfg = disable_pretrained(yaml.safe_load(open(os.path.join(a.init, 'config.yaml'))))
init_sd = torch.load(os.path.join(a.init, 'avg_model.pt'), map_location='cpu', weights_only=False)['models'][0]
if a.mode == 'tse':
    model = get_model(cfg['model']['tse_model'])(cfg['model_args']['tse_model'])
    model.load_state_dict(init_sd)
else:
    sc = cfg['model_args']['tse_model']['separator']
    model = BSRNN(sr=16000, win=sc['win'], stride=sc['stride'], feature_dim=sc['feature_dim'],
                  num_repeat=sc['num_repeat'], causal=True, nspk=3, spec_dim=2)
    msd = model.state_dict(); new = {}
    g = torch.Generator().manual_seed(0)
    for k, v in msd.items():
        src = init_sd['sep_model.' + k]
        if src.shape == v.shape: new[k] = src
        elif '.BN.' in k:  # subband_norm: (R, I, TF-map) channel blocks -> keep R, I
            bw = src.shape[-2] // 3 if k.endswith('1.weight') else src.shape[0] // 3
            new[k] = src[..., :2 * bw, :] if k.endswith('1.weight') else src[:2 * bw]
        elif 'band_masker' in k:  # (nspk*2*2*BW) output channels, nspk-major -> copy to 3 outputs
            rep = src.repeat(3, *([1] * (src.dim() - 1)))
            new[k] = rep + 0.01 * src.std() * torch.randn(rep.shape, generator=g)
        else: raise ValueError(k)
    model.load_state_dict(new)
model.to(dev)
say(f'mode {a.mode}  params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M  init {a.init}')

def forward(mix, enr=None):
    if a.mode == 'tse':
        y = model(mix, enr)
        y = y[0] if isinstance(y, (list, tuple)) else y
        return y.reshape(mix.shape[0], -1)[:, :mix.shape[-1]]
    y = model(mix)[:, :, :mix.shape[-1]]  # (B, 3, T)
    return y + (mix[:, None] - y.sum(1, keepdim=True)) / 3  # mixture consistency

# ---------------- loss / metrics ----------------
TAU = 10 ** (-30 / 10)
def tsnr(est, ref, mix):
    """per-item loss (B,): -SNR with soft threshold, or energy of est rel. to mix when ref is silent"""
    er, em = (ref ** 2).sum(-1), (mix ** 2).sum(-1) + 1e-8
    silent = er < 1e-6 * em
    l_act = 10 * torch.log10(((ref - est) ** 2).sum(-1) + TAU * er + 1e-8) - 10 * torch.log10(er + 1e-8)
    l_sil = 10 * torch.log10((est ** 2).sum(-1) + TAU * em) - 10 * torch.log10(em)
    return torch.where(silent, l_sil, l_act)

def loss_fn(y, b):
    mix = b['mix']
    if a.mode == 'tse':
        return tsnr(y, b['s1'], mix).mean()
    l01 = tsnr(y[:, 0], b['s1'], mix) + tsnr(y[:, 1], b['s2'], mix)
    l10 = tsnr(y[:, 1], b['s1'], mix) + tsnr(y[:, 0], b['s2'], mix)
    return (torch.minimum(l01, l10) / 2).mean() + 0.5 * tsnr(y[:, 2], b['noise'], mix).mean()

def si_sdr(e, r):
    e = e - e.mean(-1, keepdim=True); r = r - r.mean(-1, keepdim=True)
    t = (e * r).sum(-1, keepdim=True) / ((r ** 2).sum(-1, keepdim=True) + 1e-9) * r
    return 10 * torch.log10((t ** 2).sum(-1) / (((e - t) ** 2).sum(-1) + 1e-9) + 1e-9)

# ---------------- data ----------------
pool = Pool()
say('speech rows', len(pool.path), 'langs', len(pool.langs), 'labelled speakers', len(pool.spk_rows))
vg = MixGen(pool, a.mode, seg=a.seg, seed=999); vg.r = __import__('random').Random(999); vg.nr = np.random.default_rng(999)
VAL = [vg.sample() for _ in range(a.n_val)]
VB = [collate(VAL[i:i + 8]) for i in range(0, a.n_val, 8)]
dl = torch.utils.data.DataLoader(MixGen(pool, a.mode, seg=a.seg, seed=1), batch_size=a.bs, num_workers=a.workers,
                                 collate_fn=collate, prefetch_factor=4, persistent_workers=True)

@torch.no_grad()
def validate():
    model.eval(); L, S, A, N = [], [], [], []
    for b in VB:
        b = {k: v.to(dev) for k, v in b.items()}
        y = forward(b['mix'], b.get('enr')); L.append(loss_fn(y, b).item())
        if a.mode == 'tse':
            pres = b['absent'] < 0.5
            if pres.any(): S += (si_sdr(y[pres], b['s1'][pres]) - si_sdr(b['mix'][pres], b['s1'][pres])).tolist()
            if (~pres).any():
                A += (10 * torch.log10((y[~pres] ** 2).sum(-1) / (b['mix'][~pres] ** 2).sum(-1) + 1e-10)).tolist()
        else:
            two = (b['s1'] ** 2).sum(-1).gt(0) & (b['s2'] ** 2).sum(-1).gt(0)
            for i in torch.nonzero(two).flatten().tolist():
                p0 = si_sdr(y[i, 0], b['s1'][i]) + si_sdr(y[i, 1], b['s2'][i])
                p1 = si_sdr(y[i, 1], b['s1'][i]) + si_sdr(y[i, 0], b['s2'][i])
                base = si_sdr(b['mix'][i], b['s1'][i]) + si_sdr(b['mix'][i], b['s2'][i])
                S.append(((torch.maximum(p0, p1) - base) / 2).item())
            nz = (b['noise'] ** 2).sum(-1) > 1e-6 * (b['mix'] ** 2).sum(-1)
            if nz.any(): N += (si_sdr(y[nz, 2], b['noise'][nz])).tolist()
    model.train()
    r = dict(val_loss=float(np.mean(L)), si_sdri=float(np.mean(S)))
    if A: r['absent_out_db'] = float(np.mean(A))
    if N: r['noise_stem_si_sdr'] = float(np.mean(N))
    return r

# ---------------- optimiser ----------------
if a.mode == 'tse':
    spk = [p for n, p in model.named_parameters() if n.startswith('spk_ft')]
    rest = [p for n, p in model.named_parameters() if not n.startswith('spk_ft')]
    groups = [dict(params=rest, lr=a.lr, base=a.lr), dict(params=spk, lr=a.lr_spk, base=a.lr_spk)]
else:
    groups = [dict(params=list(model.parameters()), lr=a.lr, base=a.lr)]
opt = torch.optim.AdamW(groups, weight_decay=1e-4)
def set_lr(step):
    f = step / a.warmup if step < a.warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup)))
    for g_ in opt.param_groups: g_['lr'] = g_['base'] * f

step, best = 0, -1e9
last = os.path.join(a.exp, 'last.pt')
if os.path.exists(last):
    ck = torch.load(last, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step, best = ck['step'], ck['best']
    say(f'resumed at step {step}, best {best:.2f}')
else:
    r = validate(); say('step 0 (init)', json.dumps({k: round(v, 3) for k, v in r.items()}))
    with open(os.path.join(a.exp, 'val.jsonl'), 'a') as f: f.write(json.dumps(dict(step=0, **r)) + '\n')

model.train(); t0 = time.time(); run_steps = 0; acc = []
for b in dl:
    if step >= a.steps or (a.max_steps_run and run_steps >= a.max_steps_run): break
    b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    set_lr(step)
    y = forward(b['mix'], b.get('enr'))
    loss = loss_fn(y, b)
    opt.zero_grad(set_to_none=True); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    if torch.isfinite(loss) and torch.isfinite(gn): opt.step()
    else: say(f'step {step}: non-finite loss/grad, skipped')
    acc.append(loss.item()); step += 1; run_steps += 1
    if step % 100 == 0:
        say(f'step {step}  loss {np.mean(acc):.3f}  lr {opt.param_groups[0]["lr"]:.2e}  {(time.time() - t0) / 100:.3f} s/step'); acc = []; t0 = time.time()
    if step % a.val_every == 0 or step == a.steps:
        r = validate(); score = r['si_sdri'] - (0 if 'absent_out_db' not in r else max(0, r['absent_out_db'] + 20) * 0.2)
        is_best = score > best
        if is_best: best = score; torch.save(dict(model=model.state_dict(), step=step, val=r, args=vars(a)), os.path.join(a.exp, 'best.pt'))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best, args=vars(a)), last)
        say(f'VAL step {step}', json.dumps({k: round(v, 3) for k, v in r.items()}), 'BEST' if is_best else '')
        with open(os.path.join(a.exp, 'val.jsonl'), 'a') as f: f.write(json.dumps(dict(step=step, **r)) + '\n')
        t0 = time.time()
say('done', step)
os._exit(0)
