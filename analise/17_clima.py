"""Análises climáticas: EOF das anomalias, ENSO, resposta da produtividade ao déficit hídrico, anatomia das safras com perda,
estrutura espacial, tendências do déficit e fenologia do MODIS.
Saídas em resultados/pr/: eof.npz, eof.csv, variancia.csv, moran.csv, variograma.csv, enso.csv, enso_municipal.csv,
sensibilidade_deficit.csv, anatomia.csv, tendencias_clima.csv, fenologia.csv"""
import numpy as np
import pandas as pd
from scipy import stats

import pr_comum as c
from dados_release import garante
garante('oof_pr')
R, S, NM, NT = c.RES, c.SAFRAS, c.NM, c.NT
rng = np.random.default_rng(0)
ID = c.MUN.index.values
MESO, CZ = c.MUN.mesorregiao.values, c.MUN.cz.astype(int).values
AREA = np.nanmedian(c.AREA, 1)
T = c.tendencia(np.ones((NM, NT), bool))
A = 100 * (c.Y / T - 1)                                  # anomalia, % da tendência
REG = {'Paraná': np.ones(NM, bool), **{m: MESO == m for m in np.unique(MESO)}}
mp = lambda X, m: (AREA[m] / AREA[m].sum()) @ X[m]

# ---------------------------------------------------------------- componentes de variância (balanceado: ANOVA = REML)
def comps(X):
    n, t = X.shape; g = X.mean()
    ms = n * ((X.mean(0) - g) ** 2).sum() / (t - 1); mm = t * ((X.mean(1) - g) ** 2).sum() / (n - 1)
    me = ((X - X.mean(0) - X.mean(1)[:, None] + g) ** 2).sum() / ((n - 1) * (t - 1))
    v = np.array([max(0, (ms - me) / n), max(0, (mm - me) / t), me]); return v
z = np.load(R / 'oof/nested_loso_ambos_4.npz')
E = 100 * (c.Y - z['T'] - z['P']) / z['T']
AL = 100 * (c.Y / z['T'] - 1)
lin = []
for nome, m in REG.items():
    for oq, X in [('anomalia', AL), ('residuo', E)]:
        v = comps(X[m]); rho = v[0] / v.sum(); n = m.sum()
        bs = c.boot_safras(lambda k: (lambda q: q[0] / q.sum())(comps(X[m][:, k])), np.arange(NT), 1000)
        de = 1 + (n - 1) * rho
        lin.append(dict(regiao=nome, variavel=oq, n_mun=int(n), var_safra=v[0], var_mun=v[1], var_res=v[2], frac_safra=rho, inf=bs[0], sup=bs[1],
                        deff=de, n_efetivo=n * NT / de))
pd.DataFrame(lin).to_csv(R / 'variancia.csv', index=False); print(pd.DataFrame(lin).round(2).to_string())

# ---------------------------------------------------------------- EOF
Ac = A - A.mean(1, keepdims=True)
U, sv, Vt = np.linalg.svd(Ac, full_matrices=False); ev = sv ** 2 / (sv ** 2).sum()
for k in range(4):
    if U[:, k].sum() < 0: U[:, k] *= -1; Vt[k] *= -1
pcs = Vt[:4] * np.sqrt(NT)
r_eof = np.array([[np.corrcoef(Ac[i], pcs[k])[0, 1] for k in range(4)] for i in range(NM)])
nef = 1 / (ev ** 2).sum()
np.savez(R / 'eof.npz', r=r_eof, pcs=pcs, ev=ev, id=ID)

# ---------------------------------------------------------------- clima por janela, anomalias
cl = pd.read_csv(R / 'clima_janelas_1992_2025.csv'); cl = cl[cl.cod_ibge.isin(ID)].sort_values(['cod_ibge', 'safra'])
SL = np.arange(1992, 2026); CL = {v: cl[v].values.reshape(NM, len(SL)) for v in cl.columns[2:]}
curto = SL >= 2001
o = pd.read_csv(c.RAIZ / 'dados/oni.csv')
ONI = np.array([o[(o.seas == 'NDJ') & (o.ano == s - 1)].oni.iloc[0] for s in SL])
ASO = np.array([o[(o.seas == 'ASO') & (o.ano == s - 1)].oni.iloc[0] for s in SL])
CLS = np.where(ONI <= -.5, 'La Niña', np.where(ONI >= .5, 'El Niño', 'Neutral'))
pc = pd.DataFrame({'safra': S, **{f'PC{k+1}': pcs[k] for k in range(4)}, 'ONI_NDJ': ONI[curto], 'ONI_ASO': ASO[curto], 'classe': CLS[curto]})
for w in c.W: pc[f'DEF_W{w}'] = mp(CL[f'DEF_W{w}'][:, curto], REG['Paraná'])
pc.to_csv(R / 'eof.csv', index=False)
print('EOF', ev[:4].round(3), 'dimensao efetiva', round(nef, 2)); print(pc.drop(columns=['safra', 'classe']).corr(method='spearman').iloc[:4, 4:].round(2))

# ---------------------------------------------------------------- ENSO
def perm(x, g, a, b, n=10000):
    obs = x[g == a].mean() - x[g == b].mean()
    v = np.array([(lambda q: x[q == a].mean() - x[q == b].mean())(rng.permutation(g)) for _ in range(n)])
    return obs, (np.sum(np.abs(v) >= abs(obs) - 1e-12) + 1) / (n + 1)
lin = []
for nome, m in REG.items():
    a = mp(A, m); g = CLS[curto]
    q = dict(regiao=nome, variavel='anomalia (%)', periodo='2001-2025', **{k: a[g == k].mean() for k in ['La Niña', 'Neutral', 'El Niño']})
    q['dif'], q['p'] = perm(a, g, 'La Niña', 'El Niño'); q['rho'], q['p_rho'] = stats.spearmanr(a, ONI[curto])
    q['quebras_LN'], q['quebras_N'], q['quebras_EN'] = [f"{(a[g == k] < -15).sum()}/{(g == k).sum()}" for k in ['La Niña', 'Neutral', 'El Niño']]
    lin.append(q)
    for v in ['P', 'DEF']:
        for w in c.W:
            x = mp(CL[f'{v}_W{w}'], m)
            q = dict(regiao=nome, variavel=f'{v}_W{w} (mm)', periodo='1992-2025', **{k: x[CLS == k].mean() for k in ['La Niña', 'Neutral', 'El Niño']})
            q['dif'], q['p'] = perm(x, CLS, 'La Niña', 'El Niño', 4000); q['rho'], q['p_rho'] = stats.spearmanr(x, ONI); lin.append(q)
en = pd.DataFrame(lin); en.to_csv(R / 'enso.csv', index=False); print(en[en.regiao.isin(['Paraná', 'Oeste Paranaense', 'Sudoeste Paranaense', 'Norte Pioneiro Paranaense'])].round(2).to_string())


def fdr(p, q=.1):
    p = np.asarray(p); k = np.argsort(p); ok = p[k] <= q * np.arange(1, len(p) + 1) / len(p)
    r = np.zeros(len(p), bool); r[k[:ok.nonzero()[0].max() + 1 if ok.any() else 0]] = True; return r
em = pd.DataFrame({'cod_ibge': ID})
for nome, X, on in [('prod', A, ONI[curto])] + [(f'{v}_W{w}', CL[f'{v}_W{w}'], ONI) for v in ['P', 'DEF'] for w in c.W]:
    q = [stats.spearmanr(X[i], on) for i in range(NM)]
    em[f'rho_{nome}'], em[f'sig_{nome}'] = [k[0] for k in q], fdr([k[1] for k in q])
em.to_csv(R / 'enso_municipal.csv', index=False)
print('municipios com ENSO significativo (FDR 10%):', em.filter(like='sig_').sum().to_dict())

# ---------------------------------------------------------------- resposta ao déficit: % da tendência por 10 mm
D = np.stack([CL[f'DEF_W{w}'][:, curto] for w in c.W], 2); D = D - D.mean(1, keepdims=True)
def coef(m, k, ws=(0, 1, 2, 3)):
    X = D[m][:, k][:, :, ws].reshape(-1, len(ws)); y = Ac[m][:, k].reshape(-1); return 10 * np.linalg.lstsq(X, y, rcond=None)[0]
def r2(m, k):
    X = D[m][:, k].reshape(-1, 4); y = Ac[m][:, k].reshape(-1); b = np.linalg.lstsq(X, y, rcond=None)[0]; return 1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum()
zonas = {**REG, **{f'CZ {z}': CZ == z for z in np.unique(CZ) if (CZ == z).sum() >= 8}}
lin = []
for nome, m in zonas.items():
    b0 = coef(m, np.arange(NT)); bs = np.array([coef(m, rng.integers(0, NT, NT)) for _ in range(500)])
    q = dict(regiao=nome, n_mun=int(m.sum()), r2=r2(m, np.arange(NT)))
    for j, w in enumerate(c.W):
        q[f'b{w}'], q[f'inf{w}'], q[f'sup{w}'] = b0[j], *np.percentile(bs[:, j], [2.5, 97.5])
        q[f'def_med{w}'] = CL[f'DEF_W{w}'][m][:, curto].mean()
    lin.append(q)
sd = pd.DataFrame(lin); sd.to_csv(R / 'sensibilidade_deficit.csv', index=False); print(sd.round(2).to_string())

# ---------------------------------------------------------------- anatomia das safras
b = c.b
cu = lambda v: b[v].values.reshape(NM, NT)
z3 = {'ambos': np.load(R / 'oof/nested_loso_ambos_4.npz'), 'fev': np.load(R / 'oof/nested_loso_ambos_3.npz'), 'movel': np.load(R / 'oof/nested_movel_ambos_3.npz')}
lin = []
for nome, m in REG.items():
    q = pd.DataFrame({'safra': S, 'regiao': nome, 'ONI': ONI[curto], 'classe': CLS[curto], 'anom': mp(A, m)})
    for k, zz in z3.items(): q[f'prev_{k}'] = mp(100 * zz['P'] / zz['T'], m); 
    q['obs_loso'] = mp(100 * (c.Y / z3['ambos']['T'] - 1), m)
    q['frac_quebra'] = 100 * (c.Y[m] < .8 * z3['ambos']['T'][m]).mean(0)
    for v in ['P', 'DEF', 'Tmax', 'Usolo2', 'EVImax']:
        for w in c.W:
            x = mp(np.where(np.isfinite(cu(f'{v}_W{w}')), cu(f'{v}_W{w}'), np.nanmean(cu(f'{v}_W{w}'), 1, keepdims=True)), m)
            q[f'{v}_W{w}'] = x; q[f'z_{v}_W{w}'] = (x - x.mean()) / x.std(ddof=1)
    lin.append(q)
an = pd.concat(lin); an.to_csv(R / 'anatomia.csv', index=False)
print(an[an.regiao == 'Paraná'][['safra', 'classe', 'ONI', 'anom', 'obs_loso', 'prev_ambos', 'prev_fev', 'frac_quebra'] + [f'z_{v}_W{w}' for v in ['DEF', 'EVImax'] for w in c.W]].round(1).to_string())

# ---------------------------------------------------------------- Moran e variograma dos resíduos
la, lo = np.deg2rad(c.MUN.latitude.values), np.deg2rad(c.MUN.longitude.values)
xk, yk = 6371 * lo * np.cos(la.mean()), 6371 * la
H = np.hypot(xk[:, None] - xk, yk[:, None] - yk); viz = np.argsort(H, 1)[:, 1:7]
def moran(x): x = x - x.mean(); return (x * x[viz].mean(1)).sum() / (x ** 2).sum()
lin = []
for s in range(NT):
    q = dict(safra=S[s])
    for nome, X in [('anomalia', AL), ('residuo', E)]:
        i0 = moran(X[:, s]); v = np.array([moran(rng.permutation(X[:, s])) for _ in range(999)])
        q[f'I_{nome}'], q[f'p_{nome}'] = i0, (1 + (v >= i0).sum()) / 1000
    lin.append(q)
mo = pd.DataFrame(lin); mo.to_csv(R / 'moran.csv', index=False)
print('Moran residuo: mediana', mo.I_residuo.median().round(2), mo.I_residuo.min().round(2), mo.I_residuo.max().round(2), 'signif', (mo.p_residuo < .05).sum())
iu = np.triu_indices(NM, 1); lin = []
cor = {k: np.corrcoef(X)[iu] for k, X in [('anomalia', AL), ('residuo', E)]}
Ed = E - E.mean(0); sem = np.mean([.5 * (Ed[iu[0], s] - Ed[iu[1], s]) ** 2 for s in range(NT)], 0)
cb = np.digitize(H[iu], np.arange(0, 601, 25))
for k in np.unique(cb):
    m = cb == k
    if m.sum() > 100: lin.append(dict(h=H[iu][m].mean(), semiv=sem[m].mean(), corr_anom=cor['anomalia'][m].mean(), corr_res=cor['residuo'][m].mean(), n=int(m.sum())))
pd.DataFrame(lin).to_csv(R / 'variograma.csv', index=False); print(pd.DataFrame(lin).round(2).to_string())

# ---------------------------------------------------------------- tendências do clima 1992-2025
lin = []
for nome, m in REG.items():
    for v in ['P', 'DEF', 'ETo', 'Tmax', 'dQuente']:
        for w in c.W:
            x = mp(CL[f'{v}_W{w}'], m); ts = stats.theilslopes(x, SL); k = stats.kendalltau(SL, x)
            lin.append(dict(regiao=nome, variavel=v, W=w, decada=10 * ts[0], inf=10 * ts[2], sup=10 * ts[3], p=k[1]))
tc = pd.DataFrame(lin); tc['sig_fdr'] = tc.groupby('regiao').p.transform(lambda p: fdr(p)); tc.to_csv(R / 'tendencias_clima.csv', index=False)
print(tc[tc.regiao == 'Paraná'].round(3).to_string())

# ---------------------------------------------------------------- fenologia: data do pico de EVI
v = pd.read_csv(R / 'veg_series.csv', parse_dates=['data']); v = v[v.cod_ibge.isin(ID)]
v['d'] = (v.data - pd.to_datetime((v.safra - 1).astype(str) + '-10-01')).dt.days
def pico(g):
    g = g.sort_values('d'); y = g.EVI_mean.rolling(3, center=True, min_periods=2).mean().values; d = g.d.values
    k = np.nanargmax(np.where((d >= 40) & (d <= 150), y, -1)); amp = y[k] - np.nanmin(y[:k + 1])
    lim = y[k] - .5 * amp; sub = np.where(y[:k + 1] < lim)[0]; des = np.where(y[k:] < y[k] - .5 * (y[k] - np.nanmin(y[k:])))[0]
    return pd.Series({'pico': d[k], 'subida': d[sub[-1]] if len(sub) else np.nan, 'queda': d[k + des[0]] if len(des) else np.nan})
f = v.groupby(['cod_ibge', 'safra'])[['d', 'EVI_mean']].apply(pico).reset_index().merge(c.MUN.reset_index()[['cod_ibge', 'mesorregiao', 'cz']], on='cod_ibge')
g = f.groupby(['mesorregiao', 'safra'])[['subida', 'pico', 'queda']].median().reset_index(); g.to_csv(R / 'fenologia.csv', index=False)
print(f.groupby('mesorregiao')[['subida', 'pico', 'queda']].median())
q = f.groupby('safra')[['subida', 'pico', 'queda']].median()
print({k: (round(10 * stats.theilslopes(q[k], q.index)[0], 1), round(stats.kendalltau(q.index, q[k])[1], 4)) for k in q})
