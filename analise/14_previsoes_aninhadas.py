"""Previsões por data de emissão x grupo de preditores, com calibração aninhada.

Para cada safra de teste s, a safra sai do conjunto, a validação por safra é refeita dentro das demais e só os
resíduos internos servem para calibrar intervalos e probabilidades de s. Na origem móvel o conjunto interno tem só
safras anteriores a s. Guarda resultados/pr/oof/nested_<esquema>_<grupo>_<W>.npz com T, P (externos) e Ti, Pi [s, município, u].
Uso: 14_previsoes_aninhadas.py esquema grupo ...    (grupos: ambos clima veg era enso simples)
"""
import sys
import time

import numpy as np
import pandas as pd

import pr_comum as c
NM, NT = c.NM, c.NT


def oni():
    o = pd.read_csv(c.RAIZ / 'dados/oni.csv')
    f = lambda seas, s: o[(o.seas == seas) & (o.ano == s - 1)].oni.iloc[0]
    # trimestre que termina na data de emissão; no arquivo da NOAA, NDJ de s-1 vai de nov/s-1 a jan/s
    return {k: np.array([f(k, s) for s in c.SAFRAS]) for k in ['ASO', 'OND', 'NDJ']}


def matriz(grupo, w):
    if grupo == 'simples':
        return c.cubo([f'EVImax_W{w}'])
    if grupo == 'enso':
        # índice conhecido na emissão e sua interação com a posição do município
        o = oni()[{1: 'ASO', 2: 'OND', 3: 'NDJ', 4: 'NDJ'}[w]]
        z = lambda v: (v - v.mean()) / v.std()
        la, lo = z(c.MUN.latitude.values), z(c.MUN.longitude.values)
        return np.stack([np.outer(k, o) for k in [np.ones(NM), la, lo]], 2)
    if grupo == 'ambos+enso':
        return np.concatenate([matriz('ambos', w), matriz('enso', w)], 2)
    return c.cubo(c.feats(w, clima=grupo != 'veg', veg=grupo != 'clima', fonte='era' if grupo == 'era' else 'br'))


def roda(esq, grupo, w):
    arq = c.RES / f'oof/nested_{esq}_{grupo}_{w}.npz'
    if arq.exists():
        return
    t0 = time.time(); X = matriz(grupo, w)
    anom = grupo not in ('enso',)
    T, P = np.full((NM, NT), np.nan), np.full((NM, NT), np.nan)
    Ti, Pi = np.full((NT, NM, NT), np.nan, 'float32'), np.full((NT, NM, NT), np.nan, 'float32')
    for s in c.testes(esq):
        M = c.treino(esq, s)
        t, p = c.prevê(X, M, anom=anom)
        T[:, s], P[:, s] = t[:, s], p[:, s]
        for u in np.where(M.any(0))[0]:
            Mu = M.copy(); Mu[:, u] = False
            t, p = c.prevê(X, Mu, anom=anom)
            Ti[s, :, u], Pi[s, :, u] = t[:, u], p[:, u]
    np.savez_compressed(arq, T=T, P=P, Ti=Ti, Pi=Pi)
    print(esq, grupo, w, {k: round(v, 3) for k, v in c.metricas(T, P).items()}, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    esq, grupos = sys.argv[1], sys.argv[2:]
    for g in grupos:
        for w in [4, 3, 2, 1]:
            roda(esq, g, w)
