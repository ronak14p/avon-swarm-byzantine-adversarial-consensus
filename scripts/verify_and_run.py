#!/usr/bin/env python3
"""Rebuild, check and hash the numerical supplement, offline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(MPLCONFIGDIR=str(ROOT/".cache/mpl"), SOURCE_DATE_EPOCH="1797724800",
                  TMPDIR=str(ROOT/".cache"))
for parent in (".cache/mpl", "data", "figures"):
    Path(parent).mkdir(parents=True, exist_ok=True)

import hashlib
import itertools as it
import json
import sys
import subprocess
from fractions import Fraction
import numpy as np
import sympy as sp
import matplotlib as mpl
mpl.use("pdf")
from matplotlib import pyplot as plt

if not __debug__:
    raise RuntimeError("Assertions are required")
N, M, D, T, B = 40, 15, 4, 240, 8
STEPS = [5, 6, 9, 14, 16, 18, 19]
SEEDS = [47, 83, 113]
COUNTS = [0, 1, 2, 4, 8]
SPREAD = [0., .25, 1.]
ETA, SIGMA, BETA, AMP = .0175, .8, .85, 1.2
TARGET = np.array([2.5, -2., 1.5, -1.])
METHODS = ["mean", "trim", "median", "clip", "momentum_clip"]
ATTACKS = ["sign", "alie", "ipm", "drift"]
COLORS = ["#9f353e", "#1468a4", "#ad6900", "#8361ad", "#00796d"]
LABELS = ["Mean", "Trim", "Geo. median", "Clip", "Clip + momentum"]


def norm(x):
    return np.sqrt(np.sum(x*x, axis=-1))


def trim(x, k):
    return np.sort(x, axis=-2)[..., k:x.shape[-2]-k, :].mean(axis=-2)


def clip(x, k):
    if k == 0:
        return x.mean(axis=-2)
    z = trim(x, k)[..., None, :]
    d = norm(x-z)
    j = x.shape[-2]-2*k-1
    r = np.partition(d, j, axis=-1)[..., j:j+1]
    return (z+(x-z)*np.minimum(1., r/np.maximum(d, 1e-100))[..., None]).mean(axis=-2)


def faba(x, k):
    for _ in range(k):
        farthest = norm(x-x.mean(-2, keepdims=True)).argmax(-1)
        keep = np.arange(x.shape[-2]) != farthest[..., None]
        x = x[keep].reshape(*x.shape[:-2], x.shape[-2]-1, x.shape[-1])
    return x.mean(-2)


def median(x):
    # Fixed iteration budget, smoothed inverse distances.
    z = x.mean(axis=-2, keepdims=True)
    for _ in range(24):
        w = 1/np.sqrt(np.sum((x-z)**2, axis=-1, keepdims=True)+1e-20)
        z = (w*x).sum(axis=-2, keepdims=True)/w.sum(axis=-2, keepdims=True)
    return z[..., 0, :]


def graph(f):
    u = np.arange(N)
    bad = (u*f % N) < f
    assert bad.sum() == f
    jumps = np.array([0]+STEPS+[-j for j in STEPS])
    nb = (u[~bad, None]+jumps) % N
    fake = bad[nb]
    ids = np.where(fake, 0, np.cumsum(~bad)[nb]-1)
    W = np.zeros((N-f, N-f))
    rows = np.broadcast_to(np.arange(N-f)[:, None], nb.shape)
    np.add.at(W, (rows, np.where(fake, rows, ids)), 1/M)
    assert np.allclose(W, W.T) and np.allclose(W.sum(1), 1)
    lam = float(np.linalg.norm(W-1/(N-f), 2))
    k = int(fake.sum(1).max())
    assert 2*k < M
    cert = {}
    for method, coef in [('trim', 2), ('clip', 3)]:
        c = coef*k/(M-2*k)
        P = 1-lam**2
        gamma = 1-c-2*lam*np.sqrt(c/P)
        cert[method] = dict(c=c, gamma=float(gamma),
            contraction_bound_squared=float(1-gamma*P/2) if gamma > 0 else None,
            eta_limit=float(max(0., min(gamma*P/8, (1-BETA)/3)/(1+AMP))))
    return ids, fake, W, dict(f=f, k=k, gap=1-lam, certificates=cert)


def verify():
    n, f, z = sp.symbols("n f z", positive=True)
    h = n-f
    shift = z*h/sp.sqrt(f*(n-2*f))
    assert sp.simplify(f*(n-2*f)*shift**2/h**2-z**2) == 0
    assert sp.simplify((f*shift/h)**2-f*z**2/(n-2*f)) == 0
    a = z*sp.sqrt(h/f)
    assert sp.simplify((f*a/n)**2/8-z**2*f*h/(8*n**2)) == 0
    beta, j, t = sp.symbols("beta j t", positive=True, integer=True)
    series = sp.summation((1-beta)**2*beta**(2*j), (j, 0, t))
    assert sp.simplify(series.subs(beta, sp.Rational(17,20)) -
                       (1-sp.Rational(17,20)**(2*t+2))*sp.Rational(3,37)) == 0
    # Check the barycentric identity as a vector of node weights.
    for nn in range(3, 51):
        for ff in range(1, (nn-1)//2+1):
            hh = nn-ff
            w = Fraction(ff, nn)
            assert (1-w)/hh == Fraction(1, nn)
            assert w/hh+(1-w)*Fraction(hh-ff, hh**2) == Fraction(1, nn)
    # Finite plateau barrier in normalized units (L = zeta = 1).
    for nn in range(3, 51):
        for ff in range(1, (nn-1)//2+1):
            hh = nn-ff
            q = Fraction(ff, nn)
            # Divide every length and gradient by delta.
            shift_b = Fraction(nn, hh)
            R = (1-q)*(shift_b+10)/q
            assert q*R/(1-q)-shift_b >= 10
            assert (1-q)*q/8 == Fraction(ff*hh, 8*nn*nn)
            if ff >= 2:
                u = ff//2
                assert 2*u <= ff and 2*u <= hh
                assert Fraction(u, 32*hh) >= Fraction(ff, 96*nn)
    # Calibration of the geometric noise reduction at a fixed query.
    draws = np.random.default_rng(2026).choice([-1., 1.], (80000, 50))
    filtered = draws@((1-BETA)*BETA**np.arange(50))
    empirical = float(np.mean(filtered**2))
    assert abs(empirical-3/37) < .002
    cases = 0
    for m in range(3, 12):
        for k in range((m-1)//2+1):
            for b in range(k+1):
                h0 = m-b
                for good in it.combinations_with_replacement((-2, 0, 1), h0):
                    mu = Fraction(sum(good), h0)
                    var = sum((x-mu)**2 for x in good)/h0
                    for side in (-10, 10):
                        val = Fraction(sum(sorted(good+(side,)*b)[k:m-k]), m-2*k)
                        assert (val-mu)**2 <= var*Fraction(k, h0-k)
                        cases += 1
                witness = np.array([0.]*k+[1.]*(h0-k)+[10.]*b)[:, None]
                assert trim(witness, k)[0] == 1.
                for b0 in range(m):
                    x = np.array([0.]*(m-b0)+[100.]*b0)[:, None]
                    for agg in (trim, clip, faba):
                        assert bool(agg(x, k)[0] > 0) == (b0 > k)
                    assert bool(np.median(x) > 0) == (2*b0 >= m)
    rng = np.random.default_rng(4401)
    ratios = []
    for ff in COUNTS:
        ids, fake, W, info = graph(ff)
        k = info['k']
        X = rng.normal(size=(100, N-ff, D))
        X -= X.mean(1, keepdims=True)
        Y = np.where(fake[None, ..., None], 10*rng.normal(size=(100, N-ff, M, D)), X[:, ids])
        E = (W@norm(X)[..., None]**2)[..., 0]-norm(W@X)**2
        for key, fun in [('trim', trim), ('clip', clip)]:
            C = info['certificates'][key]
            Z = fun(Y, k)
            r = norm(Z-W@X)**2/E
            assert np.max(r) <= C['c']+1e-12
            Z = .5*(X+Z)
            ratio = np.sum((Z-Z.mean(1, keepdims=True))**2, axis=(1,2))/np.sum(X**2, axis=(1,2))
            if C['gamma'] > 0:
                assert ratio.max() <= C['contraction_bound_squared']+1e-12
            ratios.append(dict(f=ff, rule=key, max_local=float(r.max()), max_energy=float(ratio.max())))
        if 3*k < M:
            a = k/M
            limit = ((np.sqrt(2*a)+np.sqrt(a)+2*(a+a*np.sqrt(a))/(1-3*a))/(1-a))**2
            assert np.max(norm(faba(Y, k)-W@X)**2/E) <= limit+1e-12
    # A pair of cliques with a perfect matching freezes after trimming one tail.
    x = np.array([0.]*4+[1.]*4)
    rows = np.array([list(range(i//4*4, i//4*4+4))+[(i+4)%8] for i in range(8)])
    assert np.array_equal(trim(x[rows, None], 1)[:, 0], x)
    return dict(ema_estimate=empirical, trim_extremes=cases, energy_trials=ratios,
                common_fraction=str(Fraction(2, N-4)), average_fraction=str(Fraction(2*(N-2), 8*N*N)),
                ema_fraction=str(Fraction(3, 37)))


def gradient(x):
    return x-TARGET+AMP*np.sin(x)


def samples(f):
    shifts, noise = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed+1000*f)
        a = rng.normal(size=(N-f, D))
        a -= a.mean(0)
        shifts.append(a/np.sqrt((a*a).sum(1).mean()))
        noise.append(SIGMA/np.sqrt(D)*(2*rng.binomial(B, .5, (T, N-f, D))/B-1))
    return np.array(shifts), np.stack(noise, axis=1)


def run(f, spread, attack, method, graph_info, sample):
    ids, fake, W, info = graph_info
    k = info['k']
    shifts, noise = sample
    beta = BETA if method == 'momentum_clip' else 0.
    x = np.zeros_like(shifts)
    v = np.zeros_like(x)
    history, disagreement = [], []
    for step in range(T+1):
        bar = x.mean(1, keepdims=True)
        history.append(norm(gradient(bar[:, 0]))**2)
        disagreement.append((norm(x-bar)**2).mean(1))
        if step == T:
            break
        v = beta*v+(1-beta)*(gradient(x)-np.sqrt(spread)*shifts+noise[step])
        y = x-ETA*v
        batch = y[:, ids]
        if f:
            if attack == "sign":
                lie = x+8*ETA*v
            elif attack == "alie":
                lie = y.mean(1, keepdims=True)+1.5*y.std(1, keepdims=True)*np.sign(gradient(bar))
            elif attack == "ipm":
                lie = bar+80*ETA*v.mean(1, keepdims=True)
            else:
                g = gradient(bar)
                lie = x+4*(1+norm(x).max(1)[:, None, None])*g/np.maximum(norm(g)[..., None], 1e-16)
            batch = np.where(fake[None, ..., None], lie[:, :, None, :], batch)
        if method == "mean":
            move = batch.mean(2)
        elif method == "trim":
            move = trim(batch, k)
        elif method == "median":
            move = median(batch)
        else:
            move = clip(batch, k)
        x = .5*(y+move)
    h = np.asarray(history)
    assert np.isfinite(h).all()
    return dict(f=f, zeta2=spread, attack=attack, method=method,
                stationarity=h[::4].T.tolist(), tail=h[-40:].mean(0).tolist(),
                disagreement=np.mean(disagreement[-40:], axis=0).tolist())


def figures(results):
    mpl.rcParams.update({"pdf.fonttype":42, "font.size":9, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.edgecolor":"#8593a5",
                         "axes.titlelocation":"left", "axes.titleweight":"bold",
                         "axes.labelcolor":"#26394b", "text.color":"#26394b"})
    index = {(r['f'], r['zeta2'], r['attack'], r['method']):r for r in results}
    def get(f, s, a, m):
        return index[f, s, a if f else 'none', m]
    def save(fig, name, title):
        fig.savefig(f"figures/{name}.pdf", metadata={"Author":"Ronak Patel (Avon Labs)", "Title":title},
                    bbox_inches='tight', pad_inches=.08)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55))
    for i, (ax, attack) in enumerate(zip(axes, ['ipm','alie','drift'])):
        for m, c, l in zip(METHODS, COLORS, LABELS):
            y = np.array(get(4, 1., attack, m)['stationarity'])
            t = np.arange(0, T+1, 4)
            ax.fill_between(t, y.min(0), y.max(0), color=c, alpha=.11, lw=0)
            ax.semilogy(t, np.median(y, axis=0), lw=1.45, color=c, label=l)
        ax.set_title(['a   IPM', 'b   ALIE-style', 'c   Drift'][i], fontsize=10)
        ax.set_xticks([0, 80, 160, 240])
        ax.set_xlabel("Update")
        ax.grid(axis="y", alpha=.24)
    axes[0].set_ylabel("Squared gradient")
    fig.subplots_adjust(wspace=.44)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(.5, -.08), columnspacing=1.2, handlelength=1.55)
    save(fig, "paths", "Stationarity at four faulty nodes")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True)
    for j, (ax, s) in enumerate(zip(axes, SPREAD)):
        for m, c, l, mark in zip(METHODS[1:], COLORS[1:], LABELS[1:], ['o','s','^','D']):
            y = [np.median(get(f, s, 'drift', m)['tail']) for f in COUNTS]
            ax.semilogy(COUNTS, y, lw=1.45, color=c, marker=mark, ms=4, label=l)
        ax.set_title("abc"[j]+r"   $\zeta^2="+f"{s:g}$", fontsize=10)
        ax.set_xticks(COUNTS)
        ax.set_xlabel("Faulty nodes")
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel("Tail squared gradient")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, -.08))
    save(fig, "spread", "Response to drift by heterogeneity and fault count")


def manifest():
    files = ['.gitignore', 'README.md', 'scripts/verify_and_run.py', 'data/results.json',
             'figures/paths.pdf', 'figures/spread.pdf', 'paper/main.tex', 'paper/main.pdf']
    Path('SHA256SUMS.txt').write_text(''.join(
        f'{hashlib.sha256(Path(p).read_bytes()).hexdigest()}  {p}\n' for p in files))


def build_paper():
    # All fonts are in the TeX bundle or the vector figures.
    fc = ROOT/'.cache/font-root'
    conf = fc/'etc/fonts/fonts.conf'
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text('<fontconfig><dir>/fonts</dir><cachedir>/cache</cachedir></fontconfig>')
    env = dict(os.environ, FONTCONFIG_SYSROOT=str(fc), TZ='UTC')
    subprocess.run([env.get('TECTONIC', 'tectonic'), '-C', '--keep-logs', 'paper/main.tex'],
                   env=env, check=True)
    log = Path('paper/main.log').read_text()
    assert not any(key in log for key in ('Warning:', 'Overfull', 'Underfull', 'undefined'))
    for p in ['paper/main.pdf', 'figures/paths.pdf', 'figures/spread.pdf']:
        info = subprocess.check_output(['pdfinfo', p], text=True)
        assert any(line.startswith('Author:') and line.endswith('Ronak Patel (Avon Labs)')
                   for line in info.splitlines())
        subprocess.run(['qpdf', '--check', p], check=True, stdout=subprocess.DEVNULL)
    pages = subprocess.check_output(['pdftotext', 'paper/main.pdf', '-']).decode().split(chr(12))
    assert 12 <= len([p for p in pages if p.strip()]) <= 15
    assert all(s in pages[0] for s in ['Ronak Patel', 'Avon Labs', 'ronak@avonlabs.com'])
    assert all('??' not in p for p in pages)


def main():
    if sys.argv[1:] == ['--manifest-only']:
        manifest()
        return
    if sys.argv[1:] == ['--paper-only']:
        build_paper()
        manifest()
        return
    if sys.argv[1:] not in ([], ['--build']):
        raise SystemExit('Use --build, --paper-only, --manifest-only, or no options')
    checks = verify()
    rows, graphs = [], []
    for f in COUNTS:
        info = graph(f)
        graphs.append(info[-1])
        sample = samples(f)
        for s, a, m in it.product(SPREAD, ATTACKS if f else ['none'], METHODS):
            rows.append(run(f, s, a, m, info, sample))
        print("Complete for fault count", f, flush=True)
    obj = dict(settings=dict(N=N, M=M, dimension=D, steps=STEPS, updates=T, stride=4,
                             tail_length=40, batch=B, sigma=SIGMA, eta=ETA, beta=BETA,
                             amplitude=AMP, target=TARGET.tolist(), seeds=SEEDS),
               checks=checks, graphs=graphs, runs=rows)
    Path('data/results.json').write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False)+'\n')
    figures(rows)
    if sys.argv[1:] == ['--build']:
        build_paper()
    if Path('paper/main.pdf').exists():
        manifest()


if __name__ == '__main__':
    main()
