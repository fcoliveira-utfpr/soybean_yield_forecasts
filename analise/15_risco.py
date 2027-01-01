"""Intervalos e probabilidade de quebra a partir das previsões aninhadas. Tudo em unidades relativas à tendência.

Quebra: produtividade < lim x tendência municipal; no evento e na previsão a tendência é a mesma, ajustada sem a safra
de teste. Probabilidade: fração dos resíduos internos (escalados pelo desvio do município) que leva a previsão abaixo
do limiar. Recalibração: logística sobre o logito, ajustada nas probabilidades internas.
Saídas em resultados/pr/: risco_emissao.csv, risco_detalhe.csv, confiabilidade.csv, cobertura.csv, cobertura_regiao.csv,
contingencia.csv, valor.csv, risco_regiao.csv, regional_series.csv, prob_quebra.npz
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata

import pr_comum as c
from dados_release import garante
garante('oof_pr')
NM, NT, S = c.NM, c.NT, c.SAFRAS
MESO = c.MUN.mesorregiao.values
I22 = int(np.where(S == 2022)[0][0])
AREA_M = np.nanmedian(c.AREA, 1)


def carrega(esq, g, w):
    z = np.load(c.RES / f'oof/nested_{esq}_{g}_{w}.npz')
    T = z['T']
    y, p = c.Y / T - 1, z['P'] / T
    with np.errstate(invalid='ignore'):
        yi, pi = c.Y[None] / z['Ti'] - 1, z['Pi'] / z['Ti']
    return dict(y=y, p=p, yi=yi, pi=pi, ts=[s for s in range(NT) if np.isfinite(T[0, s])], T=T)


def escala(r, k=10):
    """Desvio do resíduo por município, encolhido para o desvio comum."""
    n = np.isfinite(r).sum(1)
    g = np.nanmean(r ** 2)
    return np.sqrt((np.nansum(r ** 2, 1) + k * g) / (n + k))


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def logistica(x, y, it=50, l2=1e-3):
    X = np.c_[np.ones(len(x)), x]; b = np.array([0., 1.])
    for _ in range(it):
        m = 1 / (1 + np.exp(-X @ b)); g = X.T @ (y - m) - l2 * (b - [0, 1])
        d = np.linalg.solve((X * (m * (1 - m) + 1e-9)[:, None]).T @ X + l2 * np.eye(2), g); b += d
        if abs(d).max() < 1e-8: break
    return b


def ecdf(ref, x):
    return np.searchsorted(ref, x, 'right') / len(ref)


def probs(D, lim, escalado=True, recal=False, base='mun'):
    """Probabilidade externa de quebra; base: mun, estado ou meso (uma previsão média para todos), tend (sem preditor)."""
    out = np.full((NM, NT), np.nan)

    def medio(p):
        if base == 'mun': return p
        if base == 'tend': return np.zeros_like(p)
        if base == 'estado': return np.broadcast_to(p.mean(0, keepdims=True), p.shape)
        q = p.copy()
        for m in np.unique(MESO): q[MESO == m] = p[MESO == m].mean(0, keepdims=True)
        return q
    for s in D['ts']:
        us = np.where(np.isfinite(D['pi'][s][0]))[0]
        pin, yin = medio(D['pi'][s][:, us]), D['yi'][s][:, us]
        r = yin - pin
        e = escala(r) if escalado else np.ones(NM)
        z = r / e[:, None]
        pe = medio(D['p'][:, [s]])[:, 0]
        q = ecdf(np.sort(z.ravel()), ((lim - 1) - pe) / e)
        if recal:
            pi = np.zeros_like(pin)
            for j in range(len(us)):
                ref = np.sort(np.delete(z, j, 1).ravel())
                pi[:, j] = ecdf(ref, ((lim - 1) - pin[:, j]) / e)
            b = logistica(logit(pi).ravel(), (yin < lim - 1).ravel().astype(float))
            q = 1 / (1 + np.exp(-(b[0] + b[1] * logit(q))))
        out[:, s] = q
    return out


def clim(D, lim):
    out = np.full((NM, NT), np.nan)
    for s in D['ts']:
        out[:, s] = np.nanmean(D['yi'][s] < lim - 1) if False else (D['yi'][s][np.isfinite(D['yi'][s])] < lim - 1).mean()
    return out


def auc(o, p):
    o = np.asarray(o, bool); n1, n0 = o.sum(), (~o).sum()
    return np.nan if min(n1, n0) == 0 else (rankdata(p)[o].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_dentro(o, p, ts, minimo=10):
    v = [(auc(o[:, s], p[:, s]), o[:, s].sum() * (~o[:, s]).sum()) for s in ts if minimo <= o[:, s].sum() <= NM - minimo]
    return (np.average([a for a, _ in v], weights=[n for _, n in v]), len(v)) if v else (np.nan, 0)


def resumo(D, lim, P, ts=None, ic=True, n=1000):
    ts = np.array(D['ts'] if ts is None else ts)
    o, C = D['y'] < lim - 1, clim(D, lim)
    e, r = ((P - o) ** 2).sum(0), ((C - o) ** 2).sum(0)
    bss = lambda k: 1 - e[k].sum() / r[k].sum()
    au = lambda k: auc(o[:, k].ravel(), P[:, k].ravel())
    ad, ns = auc_dentro(o, P, ts)
    q = dict(freq=o[:, ts].mean(), brier=e[ts].sum() / NM / len(ts), bss=bss(ts), auc=au(ts), auc_dentro=ad, n_safras_dentro=ns)
    if ic:
        q['bss_inf'], q['bss_sup'] = c.boot_safras(bss, ts, 2000)
        q['auc_inf'], q['auc_sup'] = c.boot_safras(au, ts, 300)
        q['aucd_inf'], q['aucd_sup'] = c.boot_safras(lambda k: auc_dentro(o, P, k)[0], ts, 300)
    return q


def cp(k, n):
    return (beta.ppf(.025, k, n - k + 1) if k else 0., beta.ppf(.975, k + 1, n - k) if k < n else 1.)


def intervalos(D, nivel=0.9):
    """Semilarguras municipais (3 métodos) e regionais (ingênua e por safra)."""
    mun = {k: np.full((NM, NT), np.nan) for k in ['comum', 'escalado', 'safra']}
    regs = {'Paraná': np.ones(NM, bool), **{m: MESO == m for m in np.unique(MESO)}}
    lin = []
    for s in D['ts']:
        us = np.where(np.isfinite(D['pi'][s][0]))[0]; n = len(us)
        r = D['yi'][s][:, us] - D['pi'][s][:, us]
        e = escala(r)
        q = lambda v: np.sort(v)[min(len(v), int(np.ceil(nivel * (len(v) + 1)))) - 1]
        q0, qe = q(np.abs(r).ravel()), q((np.abs(r) / e[:, None]).ravel())
        mun['comum'][:, s], mun['escalado'][:, s] = q0, qe * e
        # por safra: quantil, entre safras, do quantil de cobertura dentro de cada safra
        mun['safra'][:, s] = q(np.quantile(np.abs(r) / e[:, None], nivel, axis=0)) * e
        for nome, m in regs.items():
            a = AREA_M[m] / AREA_M[m].sum()
            ry, rp, ru = a @ D['y'][m, s], a @ D['p'][m, s], a @ r[m]
            ty = a @ D['yi'][s][m][:, us]
            lin.append(dict(regiao=nome, safra=S[s], obs=ry, prev=rp, q_safra=q(np.abs(ru)), q_ing=q0 * np.sqrt((a ** 2).sum()),
                            q_tend=q(np.abs(ty)), n_cal=n, ordem=int(min(n, np.ceil(nivel * (n + 1)))), n_mun=int(m.sum()),
                            tend=a @ D['T'][m, s]))
    return mun, pd.DataFrame(lin)


if __name__ == '__main__':
    grupos = ['ambos', 'clima', 'veg', 'era', 'simples', 'enso', 'ambos+enso']
    em = []
    for esq in ['loso', 'movel']:
        for g in grupos:
            for w in [1, 2, 3, 4]:
                try: D = carrega(esq, g, w)
                except FileNotFoundError: continue
                z = c.metricas(D['T'], D['p'] * D['T'])
                sk = c.skill_ic(D['T'], D['p'] * D['T'])
                l = dict(esquema=esq, grupo=g, W=w, R2=z['R2'], MAE=z['MAE'], RMSE=z['RMSE'], skill=sk[0], skill_inf=sk[1], skill_sup=sk[2])
                l |= resumo(D, 0.8, probs(D, 0.8), ic=g in ('ambos', 'clima', 'veg'))
                if g == 'ambos':
                    _, rg = intervalos(D)
                    q = rg[(rg.regiao == 'Paraná') & (rg.n_cal >= 9)]
                    k = int(((q.obs - q.prev).abs() <= q.q_safra).sum())
                    l |= dict(cob_reg=k / len(q), cob_k=k, cob_n=len(q), larg_reg=200 * q.q_safra.mean(), larg_tend=200 * q.q_tend.mean())
                em.append(l); print({k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in l.items()}, flush=True)
    pd.DataFrame(em).to_csv(c.RES / 'risco_emissao.csv', index=False)

    det, conf, cobs, cobr, cont, val, reg, salva = [], [], [], [], [], [], [], {}
    for esq in ['loso', 'movel']:
        for w in [3, 4]:
            D = carrega(esq, 'ambos', w)
            sem22 = [s for s in D['ts'] if s != I22]
            for lim in [0.7, 0.8, 0.9]:
                o = D['y'] < lim - 1
                vs = {'principal': dict(), 'resíduo comum': dict(escalado=False), 'recalibrada': dict(recal=True)}
                if lim == 0.8:
                    vs |= {'uma previsão para o estado': dict(base='estado'), 'uma por mesorregião': dict(base='meso'), 'só tendência': dict(base='tend')}
                for nome, k in vs.items():
                    P = probs(D, lim, **k)
                    salva[f'{esq}_{w}_{lim}_{nome}'] = P
                    det.append(dict(esquema=esq, W=w, limiar=lim, versao=nome, safras='todas', **resumo(D, lim, P)))
                    det.append(dict(esquema=esq, W=w, limiar=lim, versao=nome, safras='sem 2022', **resumo(D, lim, P, sem22)))
                    if nome in ('principal', 'recalibrada'):
                        cl = np.digitize(P[:, D['ts']], [.1, .2, .4, .6, .8])
                        for j in range(6):
                            m = cl == j
                            if m.sum() == 0: continue
                            oo, pp = o[:, D['ts']], P[:, D['ts']]
                            f = lambda k: oo[:, k][m[:, k]].mean() if m[:, k].any() else np.nan
                            lo, hi = c.boot_safras(f, np.arange(len(D['ts'])), 1000)
                            conf.append(dict(esquema=esq, W=w, limiar=lim, versao=nome, p=pp[m].mean(), freq=oo[m].mean(), n=int(m.sum()),
                                             n_safras=int(m.any(0).sum()), inf=lo, sup=hi))
                P, C = salva[f'{esq}_{w}_{lim}_principal'], clim(D, lim)
                if lim == 0.8:
                    for q in [.2, .3, .5]:
                        a = P[:, D['ts']] >= q; oo = o[:, D['ts']]
                        cont.append(dict(esquema=esq, W=w, aviso=q, acertos=int((a & oo).sum()), perdidas=int((~a & oo).sum()),
                                         falsos=int((a & ~oo).sum()), corretos_neg=int((~a & ~oo).sum())))
                    for r in np.arange(.02, .81, .02):
                        oo = o[:, D['ts']]; f = oo.mean(); clm = min(r, f)
                        for nome in ['principal', 'uma previsão para o estado']:
                            a = salva[f'{esq}_{w}_{lim}_{nome}'][:, D['ts']] >= r
                            custo = (a * r + (~a & oo)).mean()
                            val.append(dict(esquema=esq, W=w, versao=nome, razao=r, valor=(clm - custo) / (clm - f * r)))
                    for m in np.unique(MESO):
                        k = MESO == m; oo, pp, cc = o[k][:, D['ts']], P[k][:, D['ts']], C[k][:, D['ts']]
                        e = c.metricas(D['T'][k], (D['p'] * D['T'])[k], c.Y[k])
                        reg.append(dict(esquema=esq, W=w, mesorregiao=m, n_mun=int(k.sum()), freq=oo.mean(), skill=e['skill'], MAE=e['MAE'],
                                        bss=1 - ((pp - oo) ** 2).sum() / ((cc - oo) ** 2).sum(), auc=auc(oo.ravel(), pp.ravel()),
                                        p_media=pp.mean(), n_quebras=int(oo.sum())))
            mun, rg = intervalos(D)
            for nome, h in mun.items():
                d = (np.abs(D['y'] - D['p']) <= h)[:, D['ts']]; cs = d.mean(0)
                lo, hi = c.boot_safras(lambda k: cs[k].mean(), np.arange(len(cs)))
                linha = dict(esquema=esq, W=w, metodo=nome, cobertura=d.mean(), inf=lo, sup=hi, largura=200 * np.nanmean(h), min=cs.min(),
                             safra_min=S[D['ts'][cs.argmin()]], n_abaixo_80=int((cs < .8).sum()), n=len(cs))
                linha |= {f'cob_{m}': d[MESO == m].mean() for m in np.unique(MESO)}
                cobs.append(linha)
            rg['esquema'], rg['W'] = esq, w; cobr.append(rg)
    R = c.RES
    pd.DataFrame(det).to_csv(R / 'risco_detalhe.csv', index=False); pd.DataFrame(conf).to_csv(R / 'confiabilidade.csv', index=False)
    pd.DataFrame(cobs).to_csv(R / 'cobertura.csv', index=False); pd.DataFrame(cont).to_csv(R / 'contingencia.csv', index=False)
    pd.DataFrame(val).to_csv(R / 'valor.csv', index=False); pd.DataFrame(reg).to_csv(R / 'risco_regiao.csv', index=False)
    rg = pd.concat(cobr); rg.to_csv(R / 'regional_series.csv', index=False)
    lin = []
    for (e, w, r), q in rg[rg.n_cal >= 9].groupby(['esquema', 'W', 'regiao']):
        for nome, h in [('ingênuo', q.q_ing), ('por safra', q.q_safra)]:
            k = int(((q.obs - q.prev).abs() <= h).sum()); lo, hi = cp(k, len(q))
            lin.append(dict(esquema=e, W=w, regiao=r, metodo=nome, k=k, n=len(q), cobertura=k / len(q), inf=lo, sup=hi, largura=200 * h.mean()))
    pd.DataFrame(lin).to_csv(R / 'cobertura_regiao.csv', index=False)
    np.savez_compressed(R / 'oof/prob_quebra.npz', **{k: v.astype('float32') for k, v in salva.items()})
