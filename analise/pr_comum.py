"""Núcleo das análises do Paraná: painel município x safra, tendência, padronização e modelos.

Tudo é estimado só com as células de treino (máscara booleana M[município, safra]):
  - tendência linear por município;
  - preditores variáveis no tempo em anomalia padronizada por município;
  - penalização da ridge por validação interna em 5 grupos de safras inteiras.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dados_release import garante

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = Path(os.environ.get('PR_RES', RAIZ / 'resultados/pr')), RAIZ / 'figuras/pr'
if 'PR_RES' not in os.environ:
    garante('base_pr')
b = pd.read_csv(RES / 'base.csv').sort_values(['cod_ibge', 'safra'])
SAFRAS = np.arange(2001, 2026)
MUN = b.drop_duplicates('cod_ibge').set_index('cod_ibge')
NM, NT = len(MUN), len(SAFRAS)
assert len(b) == NM * NT
Y = b['prod'].values.reshape(NM, NT)
AREA = b['area_defasada'].values.reshape(NM, NT)
W = [1, 2, 3, 4]
BR = ['P', 'dSeco', 'ETo', 'DEF', 'EXC', 'Tmax', 'Tmin', 'TmaxAbs', 'dQuente', 'RH', 'Rs']
SOLO = ['Usolo1', 'Usolo2', 'Usolo3']
ERA = ['era_' + v for v in ['P', 'dSeco', 'ETo', 'DEF', 'EXC', 'Tmax', 'Tmin', 'TmaxAbs', 'dQuente', 'Td', 'Rg']]
VEG = ['NDVImax', 'NDVImed', 'EVImax', 'EVImed']
ESTAT = ['latitude', 'longitude', 'altitude_m', 'argila_pct', 'areia_pct', 'area_defasada']
ALFAS = np.logspace(0, 6, 25)


def feats(ate=4, clima=True, veg=True, fonte='br', mascara='', veg_ate=None):
    f = []
    if clima:
        f += [f'{v}_W{w}' for v in (BR if fonte == 'br' else ERA) + SOLO for w in W if w <= ate]
    if veg:
        f += [f'{mascara}{v}_W{w}' for v in VEG for w in W if w <= min(ate, veg_ate or 4)]
    return f


def cubo(fs):
    return b[fs].values.astype(float).reshape(NM, NT, len(fs))


def tendencia(M, Yc=None, forma='linear'):
    """Tendência de cada município ajustada nas células de treino e avaliada em todas as safras."""
    Yc = Y if Yc is None else Yc
    t = (SAFRAS - 2013.0)[None, :]
    if forma == 'media':
        return np.repeat(((Yc * M).sum(1) / M.sum(1))[:, None], NT, 1)
    n = M.sum(1, keepdims=True)
    tm, ym = (t * M).sum(1, keepdims=True) / n, (Yc * M).sum(1, keepdims=True) / n
    if forma == 'comum':
        bb = (M * (t - tm) * (Yc - ym)).sum() / (M * (t - tm) ** 2).sum()
        return ym + bb * (t - tm)
    if forma == 'quadratica':
        out = np.zeros_like(Yc)
        for i in range(NM):
            out[i] = np.polyval(np.polyfit(t[0][M[i]], Yc[i][M[i]], 2), t[0])
        return out
    bb = (M * (t - tm) * (Yc - ym)).sum(1, keepdims=True) / (M * (t - tm) ** 2).sum(1, keepdims=True)
    return ym + bb * (t - tm)


def padroniza(X, M, anom=True):
    """z por município (anom) ou global, com média e desvio das células de treino; ausentes viram 0 (a média)."""
    ok = np.isfinite(X) & M[:, :, None]
    X0 = np.where(ok, X, 0)
    if anom:
        n = np.maximum(ok.sum(1, keepdims=True), 1)
        m = X0.sum(1, keepdims=True) / n
        s = np.sqrt((np.where(ok, X - m, 0) ** 2).sum(1, keepdims=True) / n)
    else:
        n = ok.sum((0, 1), keepdims=True)
        m = X0.sum((0, 1), keepdims=True) / n
        s = np.sqrt((np.where(ok, X - m, 0) ** 2).sum((0, 1), keepdims=True) / n)
    s = np.where(s < 1e-9, np.inf, s)
    return np.clip(np.nan_to_num((X - m) / s), -6, 6)


def grupos_safra(M, k=5):
    ts = np.where(M.any(0))[0]
    g = np.full(NT, -1)
    g[ts] = np.arange(len(ts)) % k
    return g


def _zonas():
    """Zonas climáticas GYGA do município; as com menos de 15 municípios unem-se à mais próxima em graus-dia e aridez."""
    z = MUN.cz.astype(int).values
    n = pd.Series(z).value_counts(); g = sorted(n.index[n >= 15])
    return np.array([k if k in g else min(g, key=lambda q: (abs(q // 100 - k // 100), abs(q - k))) for k in z])


ZONA = _zonas()


def ridge(Z, A, M, retorna=False, zona=True):
    """Ridge com agrupamento parcial: coeficientes comuns ao estado + desvios por zona climática, mesma penalização.

    zona=False ajusta só os coeficientes comuns. Sem intercepto: anomalias e preditores têm média zero por município no
    treino. A penalização minimiza o erro em validação interna de 5 grupos de safras inteiras.
    """
    g, p = grupos_safra(M), Z.shape[2]
    zs = np.unique(ZONA) if zona else [None]
    q = p * (len(zs) + 1) if zona else p
    GG, gy = np.zeros((5, q, q)), np.zeros((5, q))
    cel = [[None] * len(zs) for _ in range(5)]
    for k in range(5):
        for j, zn in enumerate(zs):
            m = M & (g[None, :] == k)
            if zona: m = m & (ZONA == zn)[:, None]
            x, a = Z[m], A[m]; cel[k][j] = (x, a)
            G_, y_ = x.T @ x, x.T @ a
            GG[k, :p, :p] += G_; gy[k, :p] += y_
            if zona:
                b_ = slice(p * (j + 1), p * (j + 2))
                GG[k, :p, b_] = G_; GG[k, b_, :p] = G_; GG[k, b_, b_] = G_; gy[k, b_] = y_
    Gt, yt = GG.sum(0), gy.sum(0)
    err = np.zeros(len(ALFAS))
    ef = lambda B, j: B[:p] + B[p * (j + 1):p * (j + 2)] if zona else B
    for k in range(5):
        w, V = np.linalg.eigh(Gt - GG[k])
        c = V.T @ (yt - gy[k])
        B = V @ (c[:, None] / (np.maximum(w, 0)[:, None] + ALFAS[None, :]))
        for j in range(len(zs)):
            x, a = cel[k][j]
            err += ((a[:, None] - x @ ef(B, j)) ** 2).sum(0)
    al = ALFAS[err.argmin()]
    beta = np.linalg.solve(Gt + al * np.eye(q), yt)
    if retorna:
        return beta, al
    if not zona:
        return Z @ beta
    out = np.zeros(Z.shape[:2])
    for j, zn in enumerate(zs):
        out[ZONA == zn] = Z[ZONA == zn] @ ef(beta, j)
    return out


def prevê(Xc, M, anom=True, forma='linear', modelo='ridge', Yc=None, zona=True):
    """Tendência e anomalia prevista em todo o painel, com tudo estimado em M."""
    Yc = Y if Yc is None else Yc
    T = tendencia(M, Yc, forma)
    if modelo == 'tendencia' or Xc is None:
        return T, np.zeros_like(T)
    Z = padroniza(Xc, M, anom)
    return T, ridge(Z, Yc - T, M, zona=zona)


def treino(esquema, s):
    """Máscara de treino para prever a safra de índice s."""
    M = np.ones((NM, NT), bool)
    if esquema == 'loso':
        M[:, s] = False
    else:
        M[:, s:] = False
    return M


def testes(esquema):
    return range(NT) if esquema == 'loso' else range(7, NT)      # origem móvel: 2008-2025


def oof(Xc, esquema='loso', **k):
    T, P = np.full((NM, NT), np.nan), np.full((NM, NT), np.nan)
    for s in testes(esquema):
        t, a = prevê(Xc, treino(esquema, s), **k)
        T[:, s], P[:, s] = t[:, s], a[:, s]
    return T, P


def metricas(T, P, Yc=None, cel=None):
    Yc = Y if Yc is None else Yc
    m = np.isfinite(T) if cel is None else np.isfinite(T) & cel
    y, t, p = Yc[m], T[m], T[m] + P[m]
    e2, r2 = np.mean((y - p) ** 2), np.mean((y - t) ** 2)
    return dict(R2=1 - e2 / np.var(y), MAE=np.abs(y - p).mean(), RMSE=e2 ** .5, RMSE_tend=r2 ** .5, skill=1 - e2 / r2, n=int(m.sum()))


def boot_safras(f, ss, n=2000, seed=0):
    """IC 95% de f(índices de safra) reamostrando safras inteiras."""
    rng = np.random.default_rng(seed)
    ss = np.asarray(ss)
    v = np.array([f(rng.choice(ss, len(ss))) for _ in range(n)], float)
    return np.nanpercentile(v, [2.5, 97.5])


def skill_ic(T, P, Yc=None, n=2000):
    """Skill e IC por bootstrap de safras, via somas por safra."""
    Yc = Y if Yc is None else Yc
    ss = np.where(np.isfinite(T).any(0))[0]
    e, r = np.nansum((Yc - T - P) ** 2, 0), np.nansum((Yc - T) ** 2, 0)
    return 1 - e[ss].sum() / r[ss].sum(), *boot_safras(lambda k: 1 - e[k].sum() / r[k].sum(), ss, n)
