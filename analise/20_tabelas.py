"""Tabelas LaTeX do artigo e do suplemento, geradas dos resultados. Saída: artigo/round_2_TAAC/ (pasta local, fora do repositório)."""
import numpy as np
import pandas as pd

import pr_comum as c
R, OUT = c.RES, c.RAIZ / 'artigo/round_2_TAAC'
OUT.mkdir(parents=True, exist_ok=True)
EN = {'Norte Central Paranaense': 'North Central', 'Noroeste Paranaense': 'Northwest', 'Oeste Paranaense': 'West', 'Norte Pioneiro Paranaense': 'Norte Pioneiro',
      'Metropolitana de Curitiba': 'Curitiba', 'Sudoeste Paranaense': 'Southwest', 'Centro-Sul Paranaense': 'South Central', 'Centro Ocidental Paranaense': 'West Central',
      'Sudeste Paranaense': 'Southeast', 'Centro Oriental Paranaense': 'East Central', 'Paraná': 'Paraná'}
ORD = ['Noroeste Paranaense', 'Oeste Paranaense', 'Centro Ocidental Paranaense', 'Sudoeste Paranaense', 'Norte Central Paranaense', 'Norte Pioneiro Paranaense',
       'Centro-Sul Paranaense', 'Centro Oriental Paranaense', 'Sudeste Paranaense', 'Metropolitana de Curitiba']
ESQ = {'aleatorio': 'Random', 'municipio': 'Municipality out', 'loso': 'Season out', 'movel': 'Rolling origin'}
DATA = {1: 'End Oct', 2: 'End Dec', 3: 'Early Feb', 4: 'End Mar'}
le = lambda n: pd.read_csv(R / f'{n}.csv')


def f(x, d=2):
    if pd.isna(x): return '--'
    s = f'{x:.{d}f}'
    if float(s) == 0: s = s.lstrip('-')
    return '$-$' + s[1:] if s.startswith('-') else s


ic = lambda a, b, d=2: f'({f(a, d)} to {f(b, d)})'


def tabela(linhas, cab, leg, rot, al=None, tam='footnotesize', nota='', amb='table', pos='t', largura=False):
    al = al or 'l' + 'c' * (len(cab) - 1)
    corpo = ' \\\\\n'.join(l if isinstance(l, str) else ' & '.join(map(str, l)) for l in linhas)
    corpo = corpo.replace('\\midrule \\\\\n', '\\midrule\n')
    t = f'\\begin{{tabular}}{{{al}}}\n\\toprule\n{" & ".join(cab)} \\\\\n\\midrule\n{corpo} \\\\\n\\bottomrule\n\\end{{tabular}}'
    if largura: t = f'\\resizebox{{\\textwidth}}{{!}}{{%\n{t}}}'
    if largura: amb = 'tableorg'
    return f'\\begin{{{amb}}}[{pos}]\n\\caption{{{leg}}}\\label{{{rot}}}\n\\{tam}\n\\setlength{{\\tabcolsep}}{{4pt}}\n{t}\n' + (f'\n\\vspace{{2pt}}\\raggedright\\footnotesize {nota}\n' if nota else '') + f'\\end{{{amb}}}\n'


# ---------------------------------------------------------------- texto principal
q = le('risco_emissao'); q = q[q.grupo == 'ambos']; lin = []
for e in ['loso', 'movel']:
    if e == 'movel': lin.append('\\midrule')
    for _, l in q[q.esquema == e].sort_values('W').iterrows():
        lin.append([ESQ[e] if l.W == 1 else '', DATA[l.W], f'{f(l.skill)} {ic(l.skill_inf, l.skill_sup)}', f(l.MAE, 0), f'{f(l.bss)} {ic(l.bss_inf, l.bss_sup)}', f(l.auc), f(l.auc_dentro),
                    f'{int(l.cob_k)}/{int(l.cob_n)}', f(l.larg_reg, 0)])
(OUT / 'tab_datas.tex').write_text(tabela(lin, ['Scheme', 'Date', 'Skill', 'MAE', 'BSS', 'AUC', 'AUC$_w$', 'Coverage', 'Width'],
    'Performance of the forecasts by forecast date. Skill over the municipal trend, mean absolute error (MAE, kg\\,ha$^{-1}$), Brier skill score (BSS) and area under the ROC curve for yield below 80\\% of the trend, pooled (AUC) and within seasons (AUC$_w$), and coverage and mean width (\\% of the trend) of the 90\\% interval of the state mean yield. 95\\% intervals from the season bootstrap in parentheses',
    'tab:datas', al='llccccccc', largura=True))
v = le('variancia'); v = v[v.variavel == 'anomalia'].set_index('regiao'); s = le('sensibilidade_deficit').set_index('regiao'); m = le('skill_municipio')
rr = le('risco_regiao'); g = lambda e, w: rr[(rr.esquema == e) & (rr.W == w)].set_index('mesorregiao')
a3, a4, b3 = g('loso', 3), g('loso', 4), g('movel', 3); lin = []
alt = m.groupby('mesorregiao').altitude.median()
for r in ORD:
    d = sum(s.loc[r, f'def_med{w}'] for w in c.W)
    lin.append([EN[r], int(v.loc[r, 'n_mun']), f(alt[r], 0), f(d, 0), f(100 * a3.loc[r, 'freq'], 1), f(v.loc[r, 'frac_safra']), f(v.loc[r, 'n_efetivo'], 0), f(s.loc[r, 'r2']), f(a3.loc[r, 'skill']), f(a4.loc[r, 'skill']), f(b3.loc[r, 'skill']), f(a3.loc[r, 'bss'])])
P = 'Paraná'; d = sum(s.loc[P, f'def_med{w}'] for w in c.W); k = lambda e, w, col: q[(q.esquema == e) & (q.W == w)][col].iloc[0]
lin += ['\\midrule', [P, int(v.loc[P, 'n_mun']), f(m.altitude.median(), 0), f(d, 0), f(100 * k('loso', 3, 'freq'), 1), f(v.loc[P, 'frac_safra']), f(v.loc[P, 'n_efetivo'], 0), f(s.loc[P, 'r2']), f(k('loso', 3, 'skill')), f(k('loso', 4, 'skill')), f(k('movel', 3, 'skill')), f(k('loso', 3, 'bss'))]]
(OUT / 'tab_regioes.tex').write_text(tabela(lin, ['Mesoregion', '$n$', 'Alt.', 'DEF', 'SF', '$\\rho$', '$n_{ef}$', '$R^2_{DEF}$', 'SO Feb', 'SO Mar', 'RO Feb', 'BSS Feb'],
    'Water deficit, yield shortfalls and skill by mesoregion. Number of municipalities ($n$), median altitude (Alt., m), mean water deficit from October to March (DEF, mm), municipality--season records with shortfall (SF, \\%), share of variance common to the season ($\\rho$), effective sample size ($n_{ef}$), fraction of the anomaly variance explained by the water deficits of the four windows ($R^2_{DEF}$, fitted), and skill over the trend with season out (SO) and rolling origin (RO). BSS for season out',
    'tab:regioes', largura=True))

# ---------------------------------------------------------------- suplemento
S = []
v = le('validacao_inmet'); v = v[v.variavel != 'ETp_era5']; nm = {'P': 'Precipitation (mm)', 'ETo': 'ETo (mm)', 'Tmax': 'Maximum temperature ($^\\circ$C)', 'Tmin': 'Minimum temperature ($^\\circ$C)'}
S.append(tabela([[l.fonte.replace('CHIRPS', 'CHIRPS') if l.variavel == 'P' else '', nm[l.variavel], l.n, f(l.media_obs, 1), f(l.media, 1), f(l.pbias, 1), f(l.rmse, 1), f(l.r), f(l.nse)] for l in v.itertuples()],
    ['Source', 'Variable', '$n$', 'Stations', 'Product', 'PBIAS (\\%)', 'RMSE', '$r$', 'NSE'], 'Monthly municipal weather against 26 INMET automatic stations, October to March, 2007 to 2023. The comparison is not independent for BR-DWGD, which uses INMET stations', 'tab:s_inmet', al='llccccccc', largura=True))
e = le('esquemas'); e = e[(e.periodo == 'todas')]; e8 = le('esquemas'); e8 = e8[e8.periodo == '2008-2025'].set_index(['base', 'esquema', 'modelo']); MD = {'Tendencia': 'Trend', 'Ridge': 'Ridge', 'XGB': 'XGBoost', 'LGB': 'LightGBM', 'RF': 'Random forest'}; lin = []
for b in ['correta', 'desalinhada']:
    if lin: lin.append('\\midrule')
    for j, es in enumerate(ESQ):
        for i, l in enumerate(e[(e.base == b) & (e.esquema == es)].itertuples()):
            lin.append([({'correta': 'Same season', 'desalinhada': 'Negative control'}[b] if i + j == 0 else ''), ESQ[es] if i == 0 else '', MD[l.modelo], f(l.R2), f(l.MAE, 0), f(l.RMSE, 0), '--' if l.modelo == 'Tendencia' else f'{f(l.skill)} {ic(l.ic_inf, l.ic_sup)}', '--' if l.modelo == 'Tendencia' else f(e8.loc[(b, es, l.modelo), 'skill'])])
S.append(tabela(lin, ['Yield', 'Scheme', 'Model', '$R^2$', 'MAE', 'RMSE', 'Skill', 'Skill 2008--2025'], 'Performance by validation scheme and model with all predictors. MAE and RMSE in kg\\,ha$^{-1}$. In the negative control the yield of season $t-1$ is paired with the predictors of season $t$. The last column restricts all schemes to the seasons of the rolling origin', 'tab:s_esquemas', al='lllccccc', pos='p', largura=True))
k = le('contrastes'); GN = {'ambos': 'all', 'clima': 'weather', 'veg': 'vegetation', 'simples': 'EVI maximum', 'ambos+enso': 'all + ENSO', 'Ridge': 'ridge', 'XGB': 'XGBoost', 'LGB': 'LightGBM', 'RF': 'random forest'}; lin = []
p = k[k.safras == 'todas']; p2 = k[k.safras == 'sem 2022'].set_index(['esquema', 'W', 'a', 'b'])
for (a, b), x in p.groupby(['a', 'b'], sort=False):
    for w in sorted(x.W.unique()):
        l, o = [x[(x.W == w) & (x.esquema == z)].iloc[0] for z in ('loso', 'movel')]; kk = lambda z: f(p2.loc[(z, w, a, b), 'dif']) if (z, w, a, b) in p2.index else '--'
        lin.append([f'{GN[a]} $-$ {GN[b]}' if w == x.W.min() else '', DATA[w], f'{f(l.dif)} {ic(l.inf, l["sup"])}', kk('loso'), f'{f(o.dif)} {ic(o.inf, o["sup"])}', kk('movel')])
S.append(tabela(lin, ['Difference', 'Date', 'Season out', 'without 2022', 'Rolling origin', 'without 2022'], 'Differences in skill between predictor groups and between models, with 95\\% intervals from the paired bootstrap of seasons', 'tab:s_contrastes', al='llcccc', pos='p', largura=True))
k = le('sensibilidade').set_index(['caso', 'esquema']); SN = {'principal': 'Main configuration', 'mascara de soja do ano da colheita': 'Soybean mask of the harvest year', 'clima ERA5-Land e CHIRPS': 'ERA5-Land and CHIRPS weather', 'sem vegetacao de fev-mar': 'No vegetation index of Feb--Mar',
      'preditores sem anomalia municipal': 'Predictors not expressed as municipal anomaly', 'tendencia media': 'Municipal mean in place of trend', 'tendencia com inclinacao comum': 'Trend with common slope', 'tendencia quadratica': 'Quadratic trend',
      'modelo unico, sem desvio por zona': 'Common coefficients only', 'um modelo por zona climatica': 'One model per climate zone', 'um modelo por mesorregiao': 'One model per mesoregion', 'previsao de fevereiro': 'Early-February forecast'}
S.append(tabela([[SN[a]] + [z for es in ('loso', 'movel') for z in (f(k.loc[(a, es), 'R2']), f(k.loc[(a, es), 'RMSE'], 0), '--' if a == 'principal' else f'{f(k.loc[(a, es), "dif"], 3)} {ic(k.loc[(a, es), "dif_inf"], k.loc[(a, es), "dif_sup"], 3)}')] for a in SN],
    ['Configuration', '$R^2$', 'RMSE', 'Difference', '$R^2$', 'RMSE', 'Difference'], 'Sensitivity of the ridge forecast at the end of March. Columns 2 to 4 refer to season out and 5 to 7 to rolling origin. Differences are in skill units, relative to the squared error of the main trend, with 95\\% intervals. RMSE in kg\\,ha$^{-1}$', 'tab:s_sens', largura=True))
t = le('transferencia'); lin = []
for pa, no in [('mesorregiao', ORD + ['todos']), ('zona climatica', ['6801', '7601', '7701', '7801', 'todos'])]:
    if lin: lin.append('\\midrule')
    x = t[t.particao == pa].assign(grupo=lambda d: d.grupo.astype(str)).set_index(['grupo', 'esquema'])
    for r in no: lin.append([EN.get(r, 'All' if r == 'todos' else f'CZ {r}'), x.loc[(r, 'loso'), 'n_mun']] + [f(x.loc[(r, es), z]) for es in ('loso', 'movel') for z in ('conjunto', 'proprio', 'transferido')])
S.append(tabela(lin, ['Region', '$n$', 'Joint', 'Own', 'Transferred', 'Joint', 'Own', 'Transferred'], 'Skill at the end of March of the joint model, of a model trained only in the region and of a model trained only in the other regions. Columns 3 to 5 refer to season out and 6 to 8 to rolling origin', 'tab:s_transf'))
a = le('anatomia').query("regiao=='Paraná'"); ps = le('skill_safras'); ps = ps[ps.esquema == 'loso'].set_index(['safra', 'W'])
S.append(tabela([[l.safra, f(l.ONI, 1), f(l.DEF_W1, 0), f(l.DEF_W2, 0), f(l.DEF_W3, 0), f(l.DEF_W4, 0), f(l.z_EVImax_W2, 1), f(l.z_EVImax_W3, 1), f(l.z_EVImax_W4, 1), f(ps.loc[(l.safra, 3), 'obs'], 0), f(l.obs_loso, 1), f(l.prev_fev, 1), f(l.prev_ambos, 1), f(l.frac_quebra, 0)] for l in a.itertuples()],
    ['Harvest', 'ONI', 'D1', 'D2', 'D3', 'D4', 'E2', 'E3', 'E4', 'Yield', 'Obs.', 'Feb', 'Mar', 'SF'], 'Climate, vegetation and yield by season, area-weighted mean of the state. Oceanic Niño Index of November to January (ONI), water deficit of October, November and December, January, and February and March (D1 to D4, mm), standardized anomaly of the maximum EVI (E2 to E4), mean municipal yield (kg\\,ha$^{-1}$, not weighted), observed anomaly and season-out forecasts of early February and end of March (\\% of the trend), and municipalities with shortfall (SF, \\%)', 'tab:s_safras', al='l' + 'c' * 13, pos='p', largura=True))
e = le('enso'); x = lambda r, v: e[(e.regiao == r) & e.variavel.str.startswith(v)].iloc[0]; lin = []
for r in ORD + [P]:
    if r == P: lin.append('\\midrule')
    l = [EN[r]]
    for v, d in [('P_W2', 0), ('DEF_W2', 0), ('anomalia', 1)]: z = x(r, v); l += [f(z['La Niña'], d), f(z['Neutral'], d), f(z['El Niño'], d), f(z.p, 3)]
    lin.append(l)
S.append(tabela(lin, ['Region', 'LN', 'N', 'EN', '$p$', 'LN', 'N', 'EN', '$p$', 'LN', 'N', 'EN', '$p$'], 'Means by ENSO class (LN, La Niña; N, neutral; EN, El Niño) and $p$ value of the permutation test of the difference between La Niña and El Niño. Columns 2 to 5, precipitation of November and December (mm, 1992 to 2025), 6 to 9, water deficit of the same months (mm), and 10 to 13, yield anomaly (\\% of the trend, 2001 to 2025)', 'tab:s_enso', largura=True))
d = le('risco_detalhe'); d = d[d.safras == 'todas'].merge(d[d.safras == 'sem 2022'][['esquema', 'W', 'limiar', 'versao', 'bss', 'auc']], on=['esquema', 'W', 'limiar', 'versao'], suffixes=('', '_s'))
VN = {'principal': 'Municipal forecast', 'resíduo comum': 'Common residual scale', 'recalibrada': 'Logistic recalibration', 'uma previsão para o estado': 'One forecast for the state', 'uma por mesorregião': 'One per mesoregion', 'só tendência': 'Trend only'}; lin = []
for es in ('loso', 'movel'):
    if lin: lin.append('\\midrule')
    for i, l in enumerate(d[(d.esquema == es) & (d.W == 3)].itertuples()):
        lin.append([ESQ[es] if i == 0 else '', f'{100 * l.limiar:.0f}\\%' if l.versao == 'principal' else '', VN[l.versao], f(l.brier, 3), f'{f(l.bss)} {ic(l.bss_inf, l.bss_sup)}', f(l.bss_s), f(l.auc), f(l.auc_s), f'{f(l.auc_dentro)} {ic(l.aucd_inf, l.aucd_sup)}'])
S.append(tabela(lin, ['Scheme', 'Threshold', 'Version', 'Brier', 'BSS', 'BSS$^*$', 'AUC', 'AUC$^*$', 'AUC within'], 'Shortfall probabilities of the early-February forecast by threshold and version. Asterisks mark values without the 2022 harvest', 'tab:s_risco', al='lllcccccc', pos='p', largura=True))
k = le('contingencia'); S.append(tabela([[ESQ[l.esquema] if l.W == 3 and l.aviso == .2 else '', DATA[l.W] if l.aviso == .2 else '', f(l.aviso, 1), l.acertos, l.perdidas, l.falsos, l.corretos_neg, f(100 * l.acertos / (l.acertos + l.perdidas), 0), f(100 * l.falsos / (l.falsos + l.acertos), 0)] for l in k.itertuples()],
    ['Scheme', 'Date', 'Warning at', 'Hits', 'Misses', 'False alarms', 'Correct neg.', 'Detected (\\%)', 'False (\\%)'], 'Warnings issued when the shortfall probability reaches a given value (yield below 80\\% of the trend), in municipality--season records', 'tab:s_conting', al='llccccccc', largura=True))
k = le('cobertura'); MN = {'comum': 'Common width', 'escalado': 'Municipal scale', 'safra': 'Season as unit'}
S.append(tabela([[ESQ[l.esquema] if l.metodo == 'comum' and l.W == 3 else '', DATA[l.W] if l.metodo == 'comum' else '', MN[l.metodo], f'{f(100 * l.cobertura, 1)} {ic(100 * l.inf, 100 * l.sup, 1)}', f(l.largura, 0), f'{f(100 * l.min, 0)} ({l.safra_min})', f'{l.n_abaixo_80}/{l.n}'] for l in k.itertuples()],
    ['Scheme', 'Date', 'Interval', 'Coverage (\\%)', 'Width', 'Worst season (\\%)', 'Below 80\\%'], 'Coverage of the 90\\% municipal intervals, mean width (\\% of the trend), coverage of the worst season and number of seasons with coverage below 80\\%', 'tab:s_cob', al='lllcccc', largura=True))
k = le('cobertura_regiao').set_index(['esquema', 'W', 'regiao', 'metodo']); lin = []
for r in ORD + [P]:
    l = [EN[r]]
    for es in ('loso', 'movel'):
        for me in ('ingênuo', 'por safra'): z = k.loc[(es, 3, r, me)]; l += [f'{int(z.k)}/{int(z.n)} {ic(100 * z.inf, 100 * z["sup"], 0)}', f(z.largura, 0)]
    lin.append(l)
S.append(tabela(lin, ['Region', 'Independent', 'Width', 'Season', 'Width', 'Independent', 'Width', 'Season', 'Width'], 'Seasons in which the 90\\% interval of the early-February forecast covers the area-weighted mean yield, with exact 95\\% binomial intervals (\\%) and mean width (\\% of the trend). Columns 2 to 5 refer to season out and 6 to 9 to rolling origin with at least nine calibration seasons', 'tab:s_cobreg', largura=True))
k = le('tendencias_clima').set_index(['regiao', 'variavel', 'W']); lin = []
for r in ORD + [P]: lin.append([EN[r]] + [f(k.loc[(r, v, w), 'decada'], 2 if v == 'Tmax' else 1) + ('$^*$' if k.loc[(r, v, w), 'sig_fdr'] else '') for v, w in [('P', 2), ('P', 3), ('P', 4), ('DEF', 2), ('DEF', 3), ('DEF', 4), ('ETo', 2), ('ETo', 4), ('Tmax', 2), ('Tmax', 4), ('dQuente', 4)]])
S.append(tabela(lin, ['Region', 'P2', 'P3', 'P4', 'D2', 'D3', 'D4', 'E2', 'E4', 'T2', 'T4', 'H4'], 'Theil--Sen trends per decade, 1992 to 2025, of precipitation (P, mm), water deficit (D, mm), ETo (E, mm), mean maximum temperature (T, $^\\circ$C) and days above 32\\,$^\\circ$C (H) in November and December (2), January (3) and February and March (4). Asterisks mark trends significant at a false discovery rate of 10\\% within the region', 'tab:s_tend', largura=True))
k = le('fenologia'); dia = lambda x: (pd.Timestamp('2000-10-01') + pd.Timedelta(days=round(x))).strftime('%-d %b'); a_, b_ = k[k.safra.between(2003, 2009)], k[k.safra >= 2019]; lin = []
for r in ORD: lin.append([EN[r]] + [dia(z[z.mesorregiao == r][v].median()) for v in ('subida', 'pico', 'queda') for z in (k, a_, b_)])
S.append(tabela(lin, ['Region', 'All', '03--09', '19--25', 'All', '03--09', '19--25', 'All', '03--09', '19--25'], 'Median dates of half of the rise (columns 2 to 4), maximum (5 to 7) and half of the fall (8 to 10) of EVI, for the 25 harvests, for 2003 to 2009 and for 2019 to 2025', 'tab:s_feno', largura=True))
S.append(r'''\begin{table}[t]
\caption{Studies of municipal or regional soybean yield forecasting in Brazil. Metrics are those reported by the authors and are not directly comparable, because region, period, validation and target differ}\label{tab:s_lit}
\footnotesize
\begin{tabular}{p{2.2cm}p{2.2cm}p{2.8cm}p{3.9cm}}
\toprule
Study & Region & Validation & Reported performance \\
\midrule
\citet{Schwalbert2020} & Southern Brazil & Whole years withheld & MAE of 240~kg\,ha$^{-1}$ one month before harvest \\
\citet{vonBloh2023} & Brazil & Whole years withheld & Mean relative RMSE of 16\%, above 30\% in the south \\
\citet{figueiredo2016} & Paraná, four municipalities & Leave-one-out & RMSE of 210 to 350~kg\,ha$^{-1}$ with crop masks \\
\citet{BarbosadosSantos2021} & MATOPIBA & Random split & $R^2$ of 0.86 and RMSE of 186~kg\,ha$^{-1}$ two months before harvest \\
This study & Paraná, 304 municipalities & Season out, early February & $R^2$ of @R@, MAE of @M@ and RMSE of @E@~kg\,ha$^{-1}$ \\
 & & Rolling origin, early February & $R^2$ of @r@, MAE of @m@ and RMSE of @e@~kg\,ha$^{-1}$ \\
\bottomrule
\end{tabular}
\end{table}
'''.replace('@R@', f(k_ := q[(q.esquema == 'loso') & (q.W == 3)].iloc[0].R2)).replace('@M@', f(q[(q.esquema == 'loso') & (q.W == 3)].iloc[0].MAE, 0)).replace('@E@', f(q[(q.esquema == 'loso') & (q.W == 3)].iloc[0].RMSE, 0))
   .replace('@r@', f(q[(q.esquema == 'movel') & (q.W == 3)].iloc[0].R2)).replace('@m@', f(q[(q.esquema == 'movel') & (q.W == 3)].iloc[0].MAE, 0)).replace('@e@', f(q[(q.esquema == 'movel') & (q.W == 3)].iloc[0].RMSE, 0)))
(OUT / 'tabelas_suplementares.tex').write_text('\n'.join(S) + '\n')
print(len(S) + 2, 'tabelas no suplemento')
import re
for i, r in enumerate(re.findall(r'\\label\{(tab:s_\w+)\}', '\n'.join(S)), 3): print(f'S{i}', r)
