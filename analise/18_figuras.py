"""Figuras do artigo (Paraná). Uso: 18_figuras.py [nomes]. Saída: figuras/pr/*.pdf e *.png"""
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import mapas_pr as mp
import pr_comum as c
from dados_release import garante
garante('oof_pr')
plt = mp.plt
R, S = c.RES, c.SAFRAS
c.FIG.mkdir(parents=True, exist_ok=True)
ID = c.MUN.index.values
AZUL, VERDE, AMAR, VIOL, LAR, CINZA = '#2a78d6', '#1baf7a', '#eda100', '#4a3aa7', '#f47230', '#8a8984'
SEQ = LinearSegmentedColormap.from_list('seq', ['#e8f2fe', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#8f1d1e', '#c93536', '#ec7a7b', '#f6bcbc', '#efefef', '#b6d5f8', '#6aabf1', '#257de0', '#0f4a96'])
ZC = {6801: AZUL, 7801: VERDE, 7701: AMAR, 7601: VIOL}
EN = {'Norte Central Paranaense': 'North Central', 'Noroeste Paranaense': 'Northwest', 'Oeste Paranaense': 'West',
      'Norte Pioneiro Paranaense': 'Norte Pioneiro', 'Metropolitana de Curitiba': 'Curitiba', 'Sudoeste Paranaense': 'Southwest',
      'Centro-Sul Paranaense': 'South Central', 'Centro Ocidental Paranaense': 'West Central', 'Sudeste Paranaense': 'Southeast',
      'Centro Oriental Paranaense': 'East Central', 'Paraná': 'Paraná'}
TODOS = pd.read_csv(c.RAIZ / 'dados/municipios_pr.csv')
CONT = mp.dissolve(dict(zip(TODOS.cod_ibge, TODOS.mesorregiao)))
AREA = np.nanmedian(c.AREA, 1)
m_ = lambda v: dict(zip(ID, v))


def salva(f, nome):
    for e in ('pdf', 'png'): f.savefig(c.FIG / f'{nome}.{e}')
    plt.close(f); print(nome)


def titulo(ax, l, t): ax.set_title(f'({l}) {t}', loc='left', color=mp.TINTA, fontsize=8)


def limpa(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(axis='y', color=mp.GRADE, lw=0.5); ax.set_axisbelow(True)


def nomes_meso(ax, fs=6):
    for k, g in CONT.items():
        p = g.representative_point() if k != 'Metropolitana de Curitiba' else mp.shapely.Point(-49.35, -25.45)
        ax.text(p.x, p.y, EN[k].replace(' ', '\n') if ' ' in EN[k] else EN[k], ha='center', va='center', fontsize=fs, color=mp.TINTA, zorder=7,
                path_effects=[mp.matplotlib.patheffects.withStroke(linewidth=1.6, foreground='white', alpha=.85)])


def area():
    import matplotlib.patheffects  # noqa: F401
    f = plt.figure(figsize=(7.2, 6.6)); gs = f.add_gridspec(2, 2, wspace=.12, hspace=.16)
    ax = f.add_subplot(gs[0, 0]); mp.fundo(ax)
    ks = sorted(ZC); cm = ListedColormap([ZC[k] for k in ks])
    mp.coropletico(ax, m_([ks.index(z) for z in c.ZONA]), cm, BoundaryNorm(np.arange(-.5, 4), 4), CONT); nomes_meso(ax)
    est = pd.read_csv(c.RAIZ / 'dados/inmet/inmet_pr_mensal.csv').drop_duplicates('codigo')
    ax.scatter(est.longitude, est.latitude, marker='^', s=11, c='white', edgecolors=mp.TINTA, lw=.6, zorder=6)
    titulo(ax, 'a', 'Climate zones and mesoregions'); mp.escala(ax); mp.norte(ax, .05, .80)
    ax.text(-54.95, -23.75, 'PARAGUAY', fontsize=5.5, color=mp.SUAVE); ax.text(-54.95, -26.3, 'ARGENTINA', fontsize=5.5, color=mp.SUAVE)
    ax.text(-53.0, -26.8, 'SANTA CATARINA', fontsize=5.5, color=mp.SUAVE); ax.text(-51.2, -22.35, 'SÃO PAULO', fontsize=5.5, color=mp.SUAVE)
    ax.text(-48.0, -26.2, 'Atlantic\nOcean', fontsize=5.5, color='#5d86a8', style='italic', ha='center')
    ax.legend(handles=[Patch(color=ZC[k], label=f'CZ {k}') for k in ks] + [Patch(color=mp.TERRA_PR, label='Not included'),
              Line2D([], [], marker='^', ls='', mfc='white', mec=mp.TINTA, ms=4, label='INMET station')],
              loc='upper center', bbox_to_anchor=(.5, -.09), ncol=3, fontsize=6.5, handlelength=1.1, columnspacing=1.2)
    a0 = ax.inset_axes([.805, .60, .195, .40]); e = (-82, -34, -56, 13)
    mp.poligonos(a0, [g for _, g in mp.ne('ne_10m_admin_0_countries', e)], facecolor=mp.TERRA, edgecolor='#a09e97', linewidth=.25)
    mp.linhas(a0, [g for r, g in mp.ne('ne_10m_admin_1_states_provinces', e, lambda r: r['iso_a2'] == 'BR')], colors='#c9c7c0', linewidths=.2)
    mp.poligonos(a0, [mp.PR], facecolor='#d33a3b', edgecolor='none', zorder=3)
    a0.set_xlim(e[0], e[1]); a0.set_ylim(e[2], e[3]); a0.set_aspect(1.02); a0.set_xticks([]); a0.set_yticks([]); a0.set_facecolor(mp.MAR); a0.set_zorder(8)
    for pos, l, t, v, rot, bd in [((0, 1), 'b', 'Mapped soybean area', AREA / 1e3, 'Median area, 2001–2025 (10³ ha)', [1, 5, 10, 20, 30, 50, 80]),
                                  ((1, 0), 'c', 'Mean yield', c.Y.mean(1), 'kg ha$^{-1}$', [2400, 2600, 2800, 3000, 3200, 3400, 3800]),
                                  ((1, 1), 'd', 'Interannual variability', 100 * (c.Y - c.tendencia(np.ones_like(c.Y, bool))).std(1, ddof=2) / c.Y.mean(1),
                                   'SD of detrended yield (% of mean)', [8, 12, 16, 20, 24, 28, 36])]:
        ax = f.add_subplot(gs[pos]); mp.fundo(ax); pc = mp.coropletico(ax, m_(v), SEQ, BoundaryNorm(bd, 256, extend='both'), CONT)
        titulo(ax, l, t); mp.barra(f, pc, ax, rot, ticks=bd)
    salva(f, 'fig_area')


def eof():
    z = np.load(R / 'eof.npz'); e = pd.read_csv(R / 'eof.csv'); an = pd.read_csv(R / 'anatomia.csv').query("regiao=='Paraná'")
    f = plt.figure(figsize=(7.2, 5.4)); gs = f.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=.32, wspace=.12)
    for k in range(2):
        ax = f.add_subplot(gs[0, k]); mp.fundo(ax); pc = mp.coropletico(ax, m_(z['r'][:, k]), DIV, BoundaryNorm(np.arange(-1, 1.01, .2), 256), CONT)
        titulo(ax, 'ab'[k], f'EOF{k+1} ({100*z["ev"][k]:.0f}% of variance)'); mp.barra(f, pc, ax, f'Correlation of yield anomaly with PC{k+1}')
    ax = f.add_subplot(gs[1, :]); limpa(ax); cor = {'La Niña': AZUL, 'Neutral': '#b9b7b0', 'El Niño': LAR}
    ax.bar(S, an.anom, color=[cor[k] for k in e.classe], width=.72, zorder=2); ax.axhline(0, color=mp.TINTA, lw=.6)
    for s, v, fr in zip(S, an.anom, an.frac_quebra):
        if fr >= 10: ax.text(s, v - 1.2 if v < 0 else -1.5, f'{fr:.0f}%', ha='center', va='top', fontsize=6, color=mp.TINTA)
    ax.set_ylabel('Yield anomaly (% of trend)'); ax.set_xticks(S[::2]); ax.set_xlim(2000.3, 2025.7); ax.set_ylim(min(an.anom) - 5, None); ax.set_xlabel('Harvest year')
    titulo(ax, 'c', 'State mean anomaly; labels: municipalities with yield below 80% of the trend')
    ax.legend(handles=[Patch(color=v, label=k) for k, v in cor.items()], ncol=3, fontsize=6.5, loc='lower left')
    salva(f, 'fig_eof')


def quebras():
    z = np.load(R / 'oof/nested_loso_ambos_3.npz'); o, p = 100 * (c.Y / z['T'] - 1), 100 * z['P'] / z['T']
    an = pd.read_csv(R / 'anatomia.csv').query("regiao=='Paraná'").set_index('safra'); ss = sorted(an.frac_quebra.sort_values(ascending=False).index[:6])
    f, ax = plt.subplots(3, 6, figsize=(7.4, 2.75), gridspec_kw=dict(wspace=.04, hspace=.04)); nm = BoundaryNorm([-70, -50, -35, -20, -10, 10, 20, 35, 50], 256)
    d = c.b['DEF_W2'].values.reshape(c.NM, c.NT) + c.b['DEF_W3'].values.reshape(c.NM, c.NT); e = (-54.75, -47.95, -26.8, -22.4); nd = BoundaryNorm([0, 25, 50, 75, 100, 150, 200, 300], 256)
    LARS = LinearSegmentedColormap.from_list('d', ['#fdf0e6', '#fbd3b5', '#f7ab78', '#f47230', '#c9500f', '#8a3305'])
    for j, s in enumerate(ss):
        i = s - 2001
        for r, (v, cm, n) in enumerate([(d[:, i], LARS, nd), (o[:, i], DIV, nm), (p[:, i], DIV, nm)]):
            mp.fundo(ax[r, j], e, rios=False, eixos=False); pc = mp.coropletico(ax[r, j], m_(v), cm, n, None)
            if j == 5: pcs = (pcs + [pc]) if r else [pc]
        ax[0, j].set_title(f'{s}', loc='center', fontsize=8)
    for r, t in enumerate(['Water deficit\nNov–Jan (mm)', 'Observed\nanomaly (%)', 'Early-February\nforecast (%)']): ax[r, 0].set_ylabel(t, fontsize=7)
    for pc, y, h in [(pcs[0], .645, .23), (pcs[1], .12, .49)]:
        ca = f.add_axes([.915, y, .012, h]); cb = f.colorbar(pc, cax=ca); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6, length=2)
    salva(f, 'fig_quebras')


def esquemas():
    q = pd.read_csv(R / 'esquemas.csv'); q = q[q.periodo == 'todas']
    f, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw=dict(wspace=.08, width_ratios=[1.25, 1])); es = ['aleatorio', 'municipio', 'loso', 'movel']
    nm = ['Random', 'Municipality\nout', 'Season\nout', 'Rolling\norigin']; cor = {'Ridge': AZUL, 'LGB': LAR, 'XGB': VERDE, 'RF': AMAR}
    for a, b, l, t in [(ax[0], 'correta', 'a', 'Yield of the same season'), (ax[1], 'desalinhada', 'b', 'Negative control: yield of the previous season')]:
        ms = [m for m in cor if ((q.base == b) & (q.modelo == m)).any()]
        for j, m in enumerate(ms):
            x = q[(q.base == b) & (q.modelo == m)].set_index('esquema').loc[es]; px = np.arange(4) + (j - (len(ms) - 1) / 2) * .17
            a.errorbar(px, x.skill, [x.skill - x.ic_inf, x.ic_sup - x.skill], fmt='o', ms=4.5, color=cor[m], lw=1.1, label={'LGB': 'LightGBM', 'XGB': 'XGBoost', 'RF': 'Random forest'}.get(m, m))
        a.axhline(0, color=mp.TINTA, lw=.6); limpa(a); a.set_xticks(range(4)); a.set_xticklabels(nm, fontsize=7); titulo(a, l, t)
    ax[0].set_ylabel('Skill over the municipal trend'); ax[0].legend(fontsize=6.5, ncol=2, loc='lower left')
    lo = q[(q.modelo != 'Tendencia')].ic_inf.min(); ax[0].set_ylim(max(lo, -1.0) - .05, 1)
    salva(f, 'fig_esquemas')


def antecedencia():
    q = pd.read_csv(R / 'risco_emissao.csv'); d0 = pd.read_csv(R / 'risco_detalhe.csv')
    ad0 = d0[(d0.versao == 'só tendência') & (d0.safras == 'todas') & (d0.W == 3)].set_index('esquema').auc_dentro
    f, ax = plt.subplots(2, 3, figsize=(7.2, 4.5), sharex=True, gridspec_kw=dict(wspace=.3, hspace=.22))
    g = {'ambos': (AZUL, 'Weather + vegetation'), 'clima': (LAR, 'Weather only'), 'veg': (VERDE, 'Vegetation only')}
    for r, (e, ne_) in enumerate([('loso', 'Leave-one-season-out'), ('movel', 'Rolling origin')]):
        for k, (v, i, s_, t) in enumerate([('skill', 'skill_inf', 'skill_sup', 'Skill over trend'), ('bss', 'bss_inf', 'bss_sup', 'Brier skill score'), ('auc_dentro', 'aucd_inf', 'aucd_sup', 'Within-season AUC')]):
            a = ax[r, k]; limpa(a)
            for j, (n, (cor, lab)) in enumerate(g.items()):
                x = q[(q.esquema == e) & (q.grupo == n)].sort_values('W'); px = x.W + (j - 1) * .1
                a.errorbar(px, x[v], [np.maximum(x[v] - x[i], 0), np.maximum(x[s_] - x[v], 0)], color=cor, lw=1.6, marker='o', ms=4, elinewidth=.8, label=lab)
            a.axhline(.5 if k == 2 else 0, color=mp.TINTA, lw=.6)
            if k == 2: a.axhline(ad0[e], color=CINZA, lw=.9, ls='--')
            titulo(a, 'abcdef'[3 * r + k], t if r == 0 else t); a.set_xticks([1, 2, 3, 4])
            a.set_xticklabels(['End\nOct', 'End\nDec', 'Early\nFeb', 'End\nMar'], fontsize=7); a.set_ylim((.3, 1) if k == 2 else (-.75, 1))
        ax[r, 0].set_ylabel(ne_)
    ax[1, 1].legend(loc='upper center', bbox_to_anchor=(.5, -.25), ncol=3, fontsize=7); salva(f, 'fig_antecedencia')


def risco():
    q = pd.read_csv(R / 'confiabilidade.csv'); q = q[(q.W == 3) & (q.limiar == .8) & (q.versao == 'principal')]; v = pd.read_csv(R / 'valor.csv'); v = v[v.W == 3]
    f, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(wspace=.42))
    for k, (e, t) in enumerate([('loso', 'Reliability, season out'), ('movel', 'Reliability, rolling origin')]):
        x = q[q.esquema == e]; a = ax[k]; limpa(a); a.plot([0, 1], [0, 1], color=CINZA, lw=.8, ls='--')
        a.errorbar(x.p, x.freq, [np.maximum(x.freq - x.inf, 0), np.maximum(x['sup'] - x.freq, 0)], color=AZUL, marker='o', ms=4, lw=1.4, elinewidth=.8)
        for _, l in x.iterrows(): a.annotate(f'{int(l.n)} ({int(l.n_safras)})', (l.p, -.28), xytext=(0, 3), textcoords='offset points', fontsize=5, color=mp.SUAVE, rotation=90, ha='center', va='bottom')
        a.set_xlim(-.03, 1.05); a.set_ylim(-.28, 1.05); a.set_yticks(np.arange(0, 1.01, .2)); a.set_xlabel('Forecast probability'); titulo(a, 'ab'[k], t)
    ax[0].set_ylabel('Observed frequency'); a = ax[2]; limpa(a)
    for e, cor, n in [('loso', AZUL, 'Season out'), ('movel', LAR, 'Rolling origin')]:
        for ve, ls in [('principal', '-'), ('uma previsão para o estado', ':')]:
            x = v[(v.esquema == e) & (v.versao == ve)]; a.plot(x.razao, x.valor, color=cor, ls=ls, lw=1.6, label=n + (', municipal' if ls == '-' else ', state mean'))
    a.axhline(0, color=mp.TINTA, lw=.6); a.set_ylim(-.4, 1); a.set_xlabel('Cost–loss ratio'); a.set_ylabel('Relative economic value'); titulo(a, 'c', 'Economic value'); a.legend(fontsize=5.8, loc='upper right')
    salva(f, 'fig_risco')


def series():
    q = pd.read_csv(R / 'regional_series.csv'); q = q[(q.W == 3)]; rs = ['Paraná', 'Oeste Paranaense', 'Noroeste Paranaense', 'Norte Pioneiro Paranaense']
    f, ax = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True, sharey=True, gridspec_kw=dict(wspace=.06, hspace=.2))
    for k, (a, r) in enumerate(zip(ax.flat, rs)):
        x = q[(q.regiao == r) & (q.esquema == 'loso')]; limpa(a)
        a.fill_between(x.safra, 100 * (x.prev - x.q_safra), 100 * (x.prev + x.q_safra), color='#cce3fd', lw=0, label='90% interval, season as unit')
        a.fill_between(x.safra, 100 * (x.prev - x.q_ing), 100 * (x.prev + x.q_ing), color='#6aabf1', lw=0, label='90% interval, independent errors')
        a.plot(x.safra, 100 * x.prev, color='#0f4a96', lw=1.4, label='Forecast (early February)'); a.scatter(x.safra, 100 * x.obs, s=14, color=LAR, edgecolor='white', lw=.4, zorder=5, label='Observed')
        a.axhline(0, color=mp.TINTA, lw=.6); titulo(a, 'abcd'[k], EN[r])
    for a in ax[:, 0]: a.set_ylabel('Anomaly (% of trend)')
    h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc='lower center', ncol=4, fontsize=6.8, bbox_to_anchor=(.5, -.02)); salva(f, 'fig_series')


def enso():
    e = pd.read_csv(R / 'enso_municipal.csv').set_index('cod_ibge').loc[ID]; f, ax = plt.subplots(2, 3, figsize=(7.4, 4.4), gridspec_kw=dict(wspace=.05, hspace=.14)); n = BoundaryNorm(np.arange(-.7, .71, .1), 256)
    for a, l, v, t in zip(ax.flat, 'abcdef', ['P_W1', 'P_W2', 'P_W3', 'P_W4', 'DEF_W2', 'prod'], ['Rainfall, October', 'Rainfall, Nov–Dec', 'Rainfall, January', 'Rainfall, Feb–Mar', 'Water deficit, Nov–Dec', 'Yield anomaly']):
        mp.fundo(a, (-54.75, -47.95, -26.8, -22.4), rios=False, eixos=False); s = e[f'sig_{v}'].values
        pc = mp.coropletico(a, m_(e[f'rho_{v}']), DIV, n, CONT, sig=list(ID[s])); titulo(a, l, t)
    cb = f.colorbar(pc, ax=ax, orientation='horizontal', fraction=.035, pad=.04, aspect=45, ticks=np.arange(-.6, .61, .2)); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label('Spearman correlation with the Nov–Jan Oceanic Niño Index (dots: FDR < 10%)', fontsize=7); salva(f, 'fig_enso')


def deficit():
    q = pd.read_csv(R / 'sensibilidade_deficit.csv'); rs = ['Paraná', 'Noroeste Paranaense', 'Centro Ocidental Paranaense', 'Oeste Paranaense', 'Sudoeste Paranaense', 'Norte Central Paranaense', 'Norte Pioneiro Paranaense', 'Centro Oriental Paranaense', 'Centro-Sul Paranaense', 'Sudeste Paranaense']
    q = q.set_index('regiao').loc[[r for r in rs if r in set(q.regiao)]]; f, ax = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True, sharex=True, gridspec_kw=dict(wspace=.08)); y = np.arange(len(q))[::-1]
    for k, (a, t) in enumerate(zip(ax, ['October', 'November–December', 'January', 'February–March'])):
        w = k + 1; a.axvline(0, color=mp.TINTA, lw=.6); a.errorbar(q[f'b{w}'], y, xerr=[q[f'b{w}'] - q[f'inf{w}'], q[f'sup{w}'] - q[f'b{w}']], fmt='o', ms=4.5, color=AZUL, lw=1.1)
        limpa(a); a.grid(axis='x', color=mp.GRADE, lw=.5); a.grid(axis='y', visible=False); titulo(a, 'abcd'[k], t); a.set_yticks(y); a.set_yticklabels([EN[r] for r in q.index])
    f.supxlabel('Yield anomaly per 10 mm of water deficit (% of trend)', fontsize=8, y=-.02); salva(f, 'fig_deficit')


def desempenho():
    z = np.load(R / 'oof/nested_loso_ambos_3.npz'); T, P = z['T'], z['P']; sk = 1 - ((c.Y - T - P) ** 2).sum(1) / ((c.Y - T) ** 2).sum(1)
    pq = np.load(R / 'oof/prob_quebra.npz')['loso_3_0.8_principal']; ev = c.Y < .8 * T
    f, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(wspace=.05))
    for a, l, t, v, cm, n, lab in [(ax[0], 'a', 'Skill of the early-February forecast', sk, DIV, BoundaryNorm([-.6, -.4, -.2, -.05, .05, .2, .4, .6, .8], 256, extend='both'), 'Skill over trend'),
                                   (ax[1], 'b', 'Observed shortfalls', 100 * ev.mean(1), SEQ, BoundaryNorm([0, 4, 8, 12, 16, 20, 28], 256, extend='max'), 'Seasons below 80% of trend (%)'),
                                   (ax[2], 'c', 'Mean forecast probability', 100 * np.nanmean(pq, 1), SEQ, BoundaryNorm([0, 4, 8, 12, 16, 20, 28], 256, extend='max'), 'Probability (%)')]:
        mp.fundo(a, (-54.75, -47.95, -26.8, -22.4), rios=False, eixos=False); pc = mp.coropletico(a, m_(v), cm, n, CONT); titulo(a, l, t); cb = mp.barra(f, pc, a, lab)
        if l == 'a': cb.set_ticks([-.6, -.2, .05, .4, .8]); cb.set_ticklabels(['−0.6', '−0.2', '0.05', '0.4', '0.8'])
    salva(f, 'fig_desempenho')


if __name__ == '__main__':
    fs = {k: v for k, v in list(globals().items()) if callable(v) and getattr(v, '__module__', '') == '__main__' and k not in ('salva', 'titulo', 'limpa', 'nomes_meso', 'm_')}
    for n in sys.argv[1:] or fs: fs[n]()
