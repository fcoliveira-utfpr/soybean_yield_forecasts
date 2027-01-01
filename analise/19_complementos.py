"""Contrastes pareados e diagnósticos citados no texto, a partir das previsões já guardadas.
Saídas em resultados/pr/: contrastes.csv, skill_safras.csv, skill_municipio.csv, skill_sem_safra.csv"""
import numpy as np
import pandas as pd
from scipy import stats

import pr_comum as c
from dados_release import garante
garante('oof_pr')
R, S, NM, NT = c.RES, c.SAFRAS, c.NM, c.NT
MESO = c.MUN.mesorregiao.values


def le(arq):
    z = np.load(R / f'oof/{arq}.npz'); return z['T'], z['P']


def sse(q): return np.nansum((c.Y - q[0] - q[1]) ** 2, 0)
def ref(q): return np.nansum((c.Y - q[0]) ** 2, 0)


def dif(a, b, ss):
    """Skill de a menos skill de b nas safras ss; IC 95% por bootstrap de safras inteiras."""
    ea, eb, r = sse(a), sse(b), ref(b)
    assert np.allclose(np.nan_to_num(a[0]), np.nan_to_num(b[0]))      # mesma tendência de referência
    f = lambda k: (eb[k].sum() - ea[k].sum()) / r[k].sum()
    return f(ss), *c.boot_safras(f, ss)


lin = []
for esq in ['loso', 'movel']:
    ss = np.array(list(c.testes(esq))); s22 = ss[S[ss] != 2022]
    for w in c.W:
        g = {k: le(f'nested_{esq}_{k}_{w}') for k in ['ambos', 'clima', 'veg', 'simples', 'ambos+enso']}
        for a, b in [('ambos', 'clima'), ('ambos', 'veg'), ('veg', 'clima'), ('ambos+enso', 'ambos'), ('ambos', 'simples')]:
            for nome, k in [('todas', ss), ('sem 2022', s22)]:
                d = dif(g[a], g[b], k); lin.append(dict(esquema=esq, W=w, a=a, b=b, safras=nome, dif=d[0], inf=d[1], sup=d[2]))
    for m in ['XGB', 'LGB', 'RF']:
        d = dif(le(f'correta_{esq}_Ridge'), le(f'correta_{esq}_{m}'), ss)
        lin.append(dict(esquema=esq, W=4, a='Ridge', b=m, safras='todas', dif=d[0], inf=d[1], sup=d[2]))
ct = pd.DataFrame(lin); ct.to_csv(R / 'contrastes.csv', index=False); print(ct[ct.safras == 'todas'].round(3).to_string())

# ---------------------------------------------------------------- skill sem cada safra e por tipo de safra
lin = []
for esq in ['loso', 'movel']:
    for w in [3, 4]:
        q = le(f'nested_{esq}_ambos_{w}'); e, r = sse(q), ref(q); ss = np.array(list(c.testes(esq)))
        lin.append(dict(esquema=esq, W=w, caso='todas', skill=1 - e[ss].sum() / r[ss].sum()))
        for s in ss:
            k = ss[ss != s]; lin.append(dict(esquema=esq, W=w, caso=f'sem {S[s]}', skill=1 - e[k].sum() / r[k].sum()))
        fq = (c.Y < .8 * q[0]).mean(0)
        for nome, k in [('safras com quebra em 20% ou mais dos municípios', ss[fq[ss] >= .2]), ('demais safras', ss[fq[ss] < .2])]:
            lin.append(dict(esquema=esq, W=w, caso=nome, skill=1 - e[k].sum() / r[k].sum(), n=len(k), safras=' '.join(map(str, S[k])),
                            rmse=(e[k].sum() / NM / len(k)) ** .5, rmse_tend=(r[k].sum() / NM / len(k)) ** .5))
sk = pd.DataFrame(lin); sk.to_csv(R / 'skill_sem_safra.csv', index=False)
print(sk[(sk.W == 3) | ~sk.caso.str.startswith('sem')].round(3).to_string())

# ---------------------------------------------------------------- por safra
lin = []
for esq in ['loso', 'movel']:
    for w in [3, 4]:
        T, P = le(f'nested_{esq}_ambos_{w}')
        for s in c.testes(esq):
            o, p = 100 * (c.Y[:, s] / T[:, s] - 1), 100 * P[:, s] / T[:, s]; d = c.Y[:, s] - T[:, s] - P[:, s]
            lin.append(dict(esquema=esq, W=w, safra=S[s], obs=c.Y[:, s].mean(), tend=T[:, s].mean(), prev=(T + P)[:, s].mean(), anom=o.mean(), anom_prev=p.mean(),
                            MAE=np.abs(d).mean(), skill=1 - (d ** 2).sum() / ((c.Y[:, s] - T[:, s]) ** 2).sum(), r_espacial=np.corrcoef(o, p)[0, 1], quebra=100 * (o < -20).mean()))
ps = pd.DataFrame(lin); ps.to_csv(R / 'skill_safras.csv', index=False)
print(ps[ps.esquema == 'loso'].round(2).to_string())
print(ps.groupby(['esquema', 'W']).r_espacial.describe().round(2))
# parte do erro entre safras (média do estado) e dentro da safra
for w in [3, 4]:
    T, P = le(f'nested_loso_ambos_{w}'); o, d = c.Y - T, c.Y - T - P
    print('W', w, 'skill da média do estado', round(1 - (d.mean(0) ** 2).sum() / (o.mean(0) ** 2).sum(), 3),
          'skill dos desvios dentro da safra', round(1 - ((d - d.mean(0)) ** 2).sum() / ((o - o.mean(0)) ** 2).sum(), 3))

# ---------------------------------------------------------------- por município
T, P = le('nested_loso_ambos_3'); T4, P4 = le('nested_loso_ambos_4')
sm = pd.DataFrame({'cod_ibge': c.MUN.index, 'municipio': c.MUN.municipio, 'mesorregiao': MESO, 'zona': c.ZONA,
                   'skill_fev': 1 - ((c.Y - T - P) ** 2).sum(1) / ((c.Y - T) ** 2).sum(1), 'skill_mar': 1 - ((c.Y - T4 - P4) ** 2).sum(1) / ((c.Y - T4) ** 2).sum(1),
                   'MAE_mar': np.abs(c.Y - T4 - P4).mean(1), 'cv_anom': 100 * ((c.Y / T4 - 1) ** 2).mean(1) ** .5, 'altitude': c.MUN.altitude_m, 'latitude': c.MUN.latitude,
                   'area': np.nanmedian(c.AREA, 1), 'def_out_mar': sum(c.b[f'DEF_W{w}'].values.reshape(NM, NT) for w in c.W).mean(1), 'n_quebras': (c.Y < .8 * T4).sum(1)})
sm.to_csv(R / 'skill_municipio.csv', index=False)
print('municipios com skill > 0: fev', (sm.skill_fev > 0).sum(), 'mar', (sm.skill_mar > 0).sum())
print({v: [round(float(k), 2) for k in stats.spearmanr(sm.skill_mar, sm[v])] for v in ['altitude', 'cv_anom', 'area', 'def_out_mar', 'latitude']})
print(sm.groupby('mesorregiao')[['skill_fev', 'skill_mar', 'MAE_mar', 'cv_anom', 'altitude', 'def_out_mar', 'n_quebras']].median().round(2).to_string())
m = sm.zona.isin([6801]) & (sm.def_out_mar < sm.def_out_mar.quantile(.25)); print('zona fria, déficit baixo', m.sum())

# ---------------------------------------------------------------- seca pelo mês em que ocorreu: a safra 2005 contra 2022
an = pd.read_csv(R / 'anatomia.csv')
q = an[(an.safra.isin([2004, 2005, 2006, 2009, 2012, 2014, 2019, 2020, 2021, 2022, 2024])) & an.regiao.eq('Paraná')]
print(q[['safra', 'anom', 'prev_fev', 'prev_ambos'] + [f'{v}_W{w}' for v in ['P', 'DEF', 'EVImax'] for w in c.W]].round(2).to_string())
fe = pd.read_csv(R / 'fenologia.csv'); print(fe.groupby('safra')[['subida', 'pico', 'queda']].median().T.to_string())
t = pd.read_csv(R / 'tendencias_clima.csv'); print(t[t.sig_fdr].round(3).to_string())
e = pd.read_csv(R / 'enso.csv'); print(e[e.variavel.isin(['anomalia (%)', 'P_W2 (mm)', 'DEF_W2 (mm)'])].round(3).to_string())
for f in ['contingencia', 'risco_regiao']: print(f); print(pd.read_csv(R / f'{f}.csv').round(3).to_string())
cf = pd.read_csv(R / 'confiabilidade.csv'); print(cf[(cf.W == 3) & cf.limiar.isin([.7, .8]) & (cf.versao == 'principal')].round(3).to_string())
v = pd.read_csv(R / 'valor.csv'); v = v[(v.W == 3)]; print(v[v.valor > 0].groupby(['esquema', 'versao']).razao.agg(['min', 'max']), v.loc[v.groupby(['esquema', 'versao']).valor.idxmax()].round(2).to_string())
