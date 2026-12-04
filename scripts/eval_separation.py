"""S0 baseline evaluation for 2-output speech separation + AGIGO-ASV target picking.

Test-set layout: <root>/{mix,s1,s2,noise}/<id>.wav, <root>/enr/<id>_{s1,s2,absent}.wav, <root>/meta.csv
Systems: mossformer2 (ClearerVoice MossFormer2_SS_16K, one full-utterance pass), convtasnet (asteroid
Libri2Mix sepnoisy 16k), sep_s (fine-tuned causal BSRNN, $CKPT_SEP_S; first two outputs),
mixture (unprocessed: the input copied to both outputs), oracle (references).
Metrics: PIT SI-SDR / SI-SDRi, SDR (2-spk), SI-SDR of best output (1-spk), residual level of the unused output (1-spk),
PESQ-WB / eSTOI of the s1-matched output, AGIGO-ASV samresnet34 picking accuracy, accept rate at 0.45,
target-absent false accept at 0.45.
"""
import os, sys, argparse, json, time
import numpy as np, pandas as pd, soundfile as sf, torch
from concurrent.futures import ProcessPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--systems', default='mixture,oracle,convtasnet,mossformer2')
ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--save_audio', type=int, default=0, help='save separated audio for the first N mixtures')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SR, THR = 16000, 0.45
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def rd(p):
    x, sr = sf.read(p, dtype='float32'); assert sr == SR; return x

def si_sdr(est, ref):
    ref = ref - ref.mean(); est = est - est.mean()
    a_ = np.dot(est, ref) / (np.dot(ref, ref) + 1e-9)
    t = a_ * ref; e = est - t
    return 10 * np.log10((np.dot(t, t) + 1e-9) / (np.dot(e, e) + 1e-9))

def sdr(est, ref):
    """BSS-eval SDR (512-tap distortion filter), via fast_bss_eval"""
    import fast_bss_eval
    if np.sum((est - ref) ** 2) < 1e-10 * np.sum(ref ** 2): return 100.0  # identical (oracle)
    return float(fast_bss_eval.sdr(ref[None].astype(np.float64), est[None].astype(np.float64), filter_length=512, zero_mean=True)[0])

# ---------- systems ----------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tse.models import LOADERS
from tse.picker import _default as _emb_loader
def load_system(name):
    if name == 'sep_s': return LOADERS[name](os.environ['CKPT_SEP_S'], dev)
    if name == 'convtasnet':
        from asteroid.models import ConvTasNet
        m = ConvTasNet.from_pretrained('JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k').to(dev).eval()
        def run(x):
            with torch.no_grad():
                y = m(torch.from_numpy(x)[None, None].to(dev))[0].cpu().numpy()
            return [y[0, :len(x)], y[1, :len(x)]]
        return run
    run = LOADERS[name](dev)
    return run

# ---------- speaker model (target picking) ----------
emb = _emb_loader()

def pesq_stoi(args):
    ref, est = args
    from pesq import pesq
    from pystoi import stoi
    try: p = pesq(SR, ref, est, 'wb')
    except Exception: p = np.nan
    return p, stoi(ref, est, SR, extended=True)

meta = pd.read_csv(os.path.join(a.root, 'meta.csv'))
if a.limit: meta = meta.iloc[:a.limit]
R = lambda sub, i: rd(os.path.join(a.root, sub, f'{i}.wav'))
# enrollment embeddings once
enr = {}
for i, r in meta.iterrows():
    for k in (['s1', 's2', 'absent'] if r.n_spk == 2 else ['s1', 'absent']):
        enr[(r.id, k)] = emb(rd(os.path.join(a.root, 'enr', f'{r.id}_{k}.wav')))

summary = {}
pool = ProcessPoolExecutor(32)
for name in a.systems.split(','):
    run = None if name in ('mixture', 'oracle') else load_system(name)
    rows, jobs = [], []
    t0 = time.time(); audio_sec = 0
    for i, r in meta.iterrows():
        mix, s1, s2 = R('mix', r.id), R('s1', r.id), R('s2', r.id)
        audio_sec += len(mix) / SR
        if name == 'mixture': outs = [mix, mix]
        elif name == 'oracle': outs = [s1, s2] if r.n_spk == 2 else [s1, np.zeros_like(s1)]
        else: outs = run(mix)[:2]
        if a.save_audio and i < a.save_audio:
            d = os.path.join(a.out, 'audio', name); os.makedirs(d, exist_ok=True)
            for k, o in enumerate(outs): sf.write(os.path.join(d, f'{r.id}_out{k}.wav'), o, SR)
        row = dict(id=r.id, lang=r.lang, cond=r.cond, n_spk=r.n_spk)
        if r.n_spk == 2:
            p0 = si_sdr(outs[0], s1) + si_sdr(outs[1], s2)
            p1 = si_sdr(outs[1], s1) + si_sdr(outs[0], s2)
            perm = (0, 1) if p0 >= p1 else (1, 0)
            sis = [si_sdr(outs[perm[0]], s1), si_sdr(outs[perm[1]], s2)]
            base = [si_sdr(mix, s1), si_sdr(mix, s2)]
            row.update(si_sdr=np.mean(sis), si_sdri=np.mean(sis) - np.mean(base),
                       sdr=np.mean([sdr(outs[perm[0]], s1), sdr(outs[perm[1]], s2)]))
            s1_out = perm[0]
        else:
            v = [si_sdr(o, s1) for o in outs]; s1_out = int(np.argmax(v))
            other = outs[1 - s1_out]
            row.update(si_sdr=v[s1_out], si_sdri=v[s1_out] - si_sdr(mix, s1),
                       unused_out_db=10 * np.log10((other ** 2).mean() / ((mix ** 2).mean() + 1e-12) + 1e-12))
        jobs.append((s1, outs[s1_out]))
        # target picking with AGIGO-ASV
        E = [emb(o) if np.abs(o).max() > 1e-6 else None for o in outs]
        cs = [float(np.dot(e, enr[(r.id, 's1')])) if e is not None else -1 for e in E]
        ca = [float(np.dot(e, enr[(r.id, 'absent')])) if e is not None else -1 for e in E]
        row.update(pick_correct=int(int(np.argmax(cs)) == s1_out), cos_target=max(cs), accept=int(max(cs) >= THR),
                   absent_max_cos=max(ca), absent_false_accept=int(max(ca) >= THR))
        if r.n_spk == 2:
            cs2 = [float(np.dot(e, enr[(r.id, 's2')])) if e is not None else -1 for e in E]
            row.update(pick2_correct=int(int(np.argmax(cs2)) == 1 - s1_out))
        rows.append(row)
        if len(rows) % 200 == 0: print(f'  {name}: {len(rows)}/{len(meta)}', flush=True)
    rtf = (time.time() - t0) / audio_sec
    ps = list(pool.map(pesq_stoi, jobs, chunksize=8))
    df = pd.DataFrame(rows); df['pesq_s1'] = [p for p, _ in ps]; df['estoi_s1'] = [s for _, s in ps]
    df.to_csv(os.path.join(a.out, f'{name}.csv'), index=False)
    summary[name] = dict(rtf_incl_asv=rtf)
    print(f'== {name}  (RTF incl. ASV scoring {rtf:.3f})', flush=True)
    cols = ['si_sdr', 'si_sdri', 'sdr', 'pesq_s1', 'estoi_s1', 'pick_correct', 'pick2_correct', 'accept', 'absent_false_accept', 'unused_out_db']
    cols = [c for c in cols if c in df]
    t = df.groupby('cond')[cols].mean().round(3)
    print(t.to_string(), flush=True)
    summary[name]['by_cond'] = t.to_dict()
    if df.lang.nunique() > 1:
        summary[name]['by_lang'] = df.groupby('lang')[['si_sdri', 'pick_correct']].mean().round(3).to_dict()
    json.dump(summary[name], open(os.path.join(a.out, f'{name}_summary.json'), 'w'), indent=1)
    del run; torch.cuda.empty_cache()
json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
