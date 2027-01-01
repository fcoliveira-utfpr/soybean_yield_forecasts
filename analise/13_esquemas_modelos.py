"""Esquemas de validação x modelos, base correta e controle negativo (produtividade deslocada uma safra).

A referência (tendência municipal) é ajustada só no treino nos esquemas aleatório, LOSO e origem móvel. No esquema
município-fora, os municípios de teste ficam fora do treino do modelo e a tendência usa a série do próprio município,
de modo que os esquemas diferem só na partição. Controle negativo: a produtividade da safra t-1 é atribuída aos
preditores da safra t (o erro de alinhamento da base original), em todos os esquemas.
Retomável: cada combinação fica em resultados/pr/oof/*.npz. Saída: resultados/pr/esquemas.csv
Uso: 13_esquemas_modelos.py [modelos...]
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd

import pr_comum as c
warnings.filterwarnings('ignore')
OOF = c.RES / 'oof'; OOF.mkdir(exist_ok=True)
FS = c.feats()
X = c.cubo(FS)
EST = c.cubo(c.ESTAT)
NM, NT = c.NM, c.NT
Yd = np.roll(c.Y, 1, axis=1).astype(float)      # safra t recebe a produtividade de t-1; 2001 recebe a de 2000
ib = pd.read_csv(c.RAIZ / 'dados/ibge_1612_soja_pr.csv')
y0 = ib[ib.ano_colheita == 2000].set_index('cod_ibge').prod_kg_ha.reindex(c.MUN.index).values
tem0 = np.isfinite(y0)
Yd[:, 0] = np.where(tem0, y0, c.Y[:, 0])
VAL_D = np.ones((NM, NT), bool); VAL_D[:, 0] = tem0


def modelo(nome):
    import lightgbm as lgb, xgboost as xgb
    from sklearn.ensemble import RandomForestRegressor
    if nome == 'LGB':
        return [lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=l, min_child_samples=k, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=3, random_state=0) for l, k in [(4, 50), (8, 50), (16, 100)]]
    if nome == 'XGB':
        return [xgb.XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=d, subsample=0.8, colsample_bytree=0.5,
                min_child_weight=20, tree_method='hist', n_jobs=3, random_state=0) for d in [2, 3, 5]]
    return [RandomForestRegressor(n_estimators=200, min_samples_leaf=k, max_features=0.33, max_samples=0.5, n_jobs=3,
            random_state=0) for k in [5, 20, 60]]


def ajusta(nome, Z, A, M, te):
    if nome == 'Ridge':
        return c.ridge(Z, A, M)[te]
    Zt = np.concatenate([Z, EST], 2)
    g = c.grupos_safra(M, 3)
    g = np.broadcast_to(g, (NM, NT))
    err = []
    for m in modelo(nome):
        e = 0
        for k in range(3):
            tr, va = M & (g != k), M & (g == k)
            e += ((A[va] - m.fit(Zt[tr], A[tr]).predict(Zt[va])) ** 2).sum()
        err.append(e)
    return modelo(nome)[int(np.argmin(err))].fit(Zt[M], A[M]).predict(Zt[te])


def dobras(esq, val):
    rng = np.random.default_rng(1)
    if esq == 'aleatorio':
        f = rng.integers(0, 10, (NM, NT))
        return [(val & (f != k), val & (f == k)) for k in range(10)]
    if esq == 'municipio':
        f = rng.permutation(NM) % 10
        return [(val & (f != k)[:, None], val & (f == k)[:, None]) for k in range(10)]
    out = []
    for s in (range(NT) if esq == 'loso' else range(7, NT)):
        te = np.zeros((NM, NT), bool); te[:, s] = True
        out.append((val & c.treino('loso' if esq == 'loso' else 'movel', s), val & te))
    return out


def roda(base, esq, nome):
    arq = OOF / f'{base}_{esq}_{nome}.npz'
    Yc, val = (c.Y, np.ones((NM, NT), bool)) if base == 'correta' else (Yd, VAL_D)
    if arq.exists():
        z = np.load(arq); return z['T'], z['P'], Yc
    T, P = np.full((NM, NT), np.nan), np.full((NM, NT), np.nan)
    for tr, te in dobras(esq, val):
        t = c.tendencia(val if esq == 'municipio' else tr, Yc)
        T[te] = t[te]
        P[te] = 0 if nome == 'Tendencia' else ajusta(nome, c.padroniza(X, val if esq == 'municipio' else tr), Yc - t, tr, te)
    np.savez_compressed(arq, T=T, P=P)
    return T, P, Yc


if __name__ == '__main__':
    mods = sys.argv[1:] or ['Tendencia', 'Ridge', 'XGB', 'LGB', 'RF']
    r = []
    for nome in mods:
        for base in (['correta', 'desalinhada'] if nome in ('Tendencia', 'Ridge', 'LGB') else ['correta']):
            for esq in ['aleatorio', 'municipio', 'loso', 'movel']:
                t0 = time.time(); T, P, Yc = roda(base, esq, nome)
                for per, cel in [('todas', None), ('2008-2025', np.broadcast_to(c.SAFRAS >= 2008, (NM, NT)))]:
                    q = c.metricas(T, P, Yc, cel)
                    if per == 'todas':
                        q['ic_inf'], q['ic_sup'] = c.skill_ic(T, P, Yc)[1:]
                    r.append(dict(base=base, esquema=esq, modelo=nome, periodo=per, **q))
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r[-2].items()}, f'{time.time()-t0:.0f}s', flush=True)
    pd.DataFrame(r).to_csv(c.RES / ('esquemas.csv' if len(mods) == 5 else f'esquemas_{"_".join(mods)}.csv'), index=False)
