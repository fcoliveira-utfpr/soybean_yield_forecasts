"""Sensibilidade da ridge (LOSO e origem móvel) às escolhas de dados e de desenho, com diferença pareada por bootstrap de safras.
Saída: resultados/pr/sensibilidade.csv, transferencia.csv"""
import numpy as np
import pandas as pd

import pr_comum as c
NM, NT = c.NM, c.NT
MESO = c.MUN.mesorregiao.values
CZG = c.ZONA


def por_grupo(X, G, esq):
    T, P = np.full((NM, NT), np.nan), np.full((NM, NT), np.nan)
    for s in c.testes(esq):
        M = c.treino(esq, s); t = c.tendencia(M); Z = c.padroniza(X, M); T[:, s] = t[:, s]
        for g in np.unique(G):
            Mg = M & (G == g)[:, None]
            P[G == g, s] = c.ridge(Z, c.Y - t, Mg, zona=False)[G == g, s]
    return T, P


def transfere(X, G, esq='loso'):
    """Sem a safra e sem a região de teste no treino do modelo."""
    T, P = np.full((NM, NT), np.nan), np.full((NM, NT), np.nan)
    for s in c.testes(esq):
        M = c.treino(esq, s); t = c.tendencia(M); Z = c.padroniza(X, M); T[:, s] = t[:, s]
        for g in np.unique(G):
            P[G == g, s] = c.ridge(Z, c.Y - t, M & (G != g)[:, None])[G == g, s]
    return T, P


def dif(a, b):
    """Skill de a menos skill de b, mesmas safras, IC por bootstrap de safras."""
    ea, eb = [np.nansum((c.Y - q[0] - q[1]) ** 2, 0) for q in (a, b)]
    r = np.nansum((c.Y - b[0]) ** 2, 0); ss = np.where(np.isfinite(b[0]).any(0))[0]
    f = lambda k: (eb[k].sum() - ea[k].sum()) / r[k].sum()
    return f(ss), *c.boot_safras(f, ss)


if __name__ == '__main__':
    lin, tr = [], []
    for esq in ['loso', 'movel']:
        X = c.cubo(c.feats()); ref = c.oof(X, esq)
        X3 = c.cubo(c.feats(3))
        casos = {
            'principal': lambda: ref,
            'mascara de soja do ano da colheita': lambda: c.oof(c.cubo(c.feats(mascara='mesma_')), esq),
            'clima ERA5-Land e CHIRPS': lambda: c.oof(c.cubo(c.feats(fonte='era')), esq),
            'sem vegetacao de fev-mar': lambda: c.oof(c.cubo(c.feats(veg_ate=3)), esq),
            'preditores sem anomalia municipal': lambda: c.oof(X, esq, anom=False),
            'tendencia media': lambda: c.oof(X, esq, forma='media'),
            'tendencia com inclinacao comum': lambda: c.oof(X, esq, forma='comum'),
            'tendencia quadratica': lambda: c.oof(X, esq, forma='quadratica'),
            'modelo unico, sem desvio por zona': lambda: c.oof(X, esq, zona=False),
            'um modelo por zona climatica': lambda: por_grupo(X, CZG, esq),
            'um modelo por mesorregiao': lambda: por_grupo(X, MESO, esq),
            'previsao de fevereiro': lambda: c.oof(X3, esq)}
        for nome, f in casos.items():
            q = f(); m = c.metricas(*q); d = dif(q, ref)
            lin.append(dict(esquema=esq, caso=nome, **m, dif=d[0], dif_inf=d[1], dif_sup=d[2]))
            print(esq, nome, {k: round(float(v), 3) for k, v in lin[-1].items() if not isinstance(v, str)}, flush=True)
        for nome, G in [('mesorregiao', MESO), ('zona climatica', CZG)]:
            t, g_, p_ = transfere(X, G, esq), por_grupo(X, G, esq), ref
            for g in np.unique(G):
                cel = np.broadcast_to((G == g)[:, None], (NM, NT))
                tr.append(dict(esquema=esq, particao=nome, grupo=g, n_mun=int((G == g).sum()),
                               conjunto=c.metricas(*p_, cel=cel)['skill'], proprio=c.metricas(*g_, cel=cel)['skill'],
                               transferido=c.metricas(*t, cel=cel)['skill']))
            tr.append(dict(esquema=esq, particao=nome, grupo='todos', n_mun=NM, conjunto=c.metricas(*p_)['skill'],
                           proprio=c.metricas(*g_)['skill'], transferido=c.metricas(*t)['skill']))
    pd.DataFrame(lin).to_csv(c.RES / 'sensibilidade.csv', index=False)
    t = pd.DataFrame(tr); t.to_csv(c.RES / 'transferencia.csv', index=False); print(t.round(2).to_string())
