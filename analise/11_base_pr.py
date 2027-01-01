"""Base do Paraná inteiro: painel município x safra (2001-2025), com preditores por janela de meses.

Janelas (datas de emissão no fim de cada uma): W1 out; W2 nov-dez; W3 jan; W4 fev-mar.
Clima principal: BR-DWGD diário (brdwgd_clima_pr.py). Balanço hídrico diário de Thornthwaite e Mather (1955),
CAD = 100 mm, contínuo desde 1/1/1991. Umidade do solo: ERA5-Land. Clima alternativo, disponível quase em tempo
real: ERA5-Land + CHIRPS. Vegetação: MODIS Terra + Aqua; um composto só entra na janela em que TERMINA (início + 15
dias), para que nada posterior à data de emissão seja usado. Máscara principal: mapa de soja do ano anterior.
Seleção: 25 safras de produtividade no IBGE e área de soja mediana >= AREA_MIN ha no mapa.
Saídas: resultados/pr/base.csv, bh_mensal.csv, selecao.csv, veg_series.csv
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from dados_release import garante

garante('gee_pr', 'brdwgd_pr')
RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / 'resultados/pr'
GEE = RAIZ / 'dados/gee_pr'
CAD, AREA_MIN, FRAC_MIN = 100.0, 1000, 0.3
JAN = {10: 1, 11: 2, 12: 2, 1: 3, 2: 4, 3: 4}


def le(prod):
    return pd.concat([pd.read_csv(a) for a in sorted(glob.glob(str(GEE / f'{prod}_[0-9]*.csv')))], ignore_index=True)


def balanco(P, E, cad=CAD):
    """Thornthwaite-Mather diário, municípios nas linhas. Devolve deficiência, excedente e armazenamento (mm)."""
    S = np.full(P.shape[0], cad)
    D, X, A = np.zeros_like(P), np.zeros_like(P), np.zeros_like(P)
    for t in range(P.shape[1]):
        d = P[:, t] - E[:, t]
        novo = np.where(d < 0, S * np.exp(np.minimum(d, 0) / cad), np.minimum(cad, S + d))
        ea = np.where(d < 0, P[:, t] + S - novo, E[:, t])
        D[:, t], X[:, t], A[:, t] = E[:, t] - ea, np.where(d < 0, 0, S + d - novo), novo
        S = novo
    return D, X, A


def larga(g, vs):
    u = g.unstack('w')
    u.columns = [f'{v}_W{w}' for v, w in u.columns]
    return u


# ---------------------------------------------------------------- BR-DWGD
d = pd.read_parquet(RAIZ / 'dados/brdwgd_pr/diario.parquet').sort_values(['cod_ibge', 'data'])
nm = d.cod_ibge.nunique()
sh = (nm, -1)
D, X, A = balanco(d.pr.values.reshape(sh).astype(float), d.ET.values.reshape(sh).astype(float))
d['DEF'], d['EXC'], d['ARM'] = D.ravel(), X.ravel(), A.ravel()
d['ano'], d['mes'] = d.data.dt.year, d.data.dt.month
bm = d.groupby(['cod_ibge', 'ano', 'mes']).agg(P=('pr', 'sum'), ETo=('ET', 'sum'), DEF=('DEF', 'sum'), EXC=('EXC', 'sum'),
                                                Tmax=('Tmax', 'mean'), Tmin=('Tmin', 'mean')).reset_index()
bm.round(3).to_csv(RES / 'bh_mensal.csv', index=False)
s = d[d.mes.isin(JAN)].copy()
s['safra'], s['w'] = s.ano + (s.mes >= 10), s.mes.map(JAN)
s['dSeco'], s['dQuente'], s['TmaxAbs'] = (s.pr < 1) * 1, (s.Tmax > 32) * 1, s.Tmax
AGG = {'pr': 'sum', 'dSeco': 'sum', 'ET': 'sum', 'DEF': 'sum', 'EXC': 'sum', 'Tmax': 'mean', 'Tmin': 'mean',
       'TmaxAbs': 'max', 'dQuente': 'sum', 'RH': 'mean', 'Rs': 'sum'}
g = s[s.safra.between(1992, 2025)].groupby(['cod_ibge', 'safra', 'w']).agg(AGG).rename(columns={'pr': 'P', 'ET': 'ETo'})
clima = larga(g, AGG)
clima.reset_index().round(4).to_csv(RES / 'clima_janelas_1992_2025.csv', index=False)

# ---------------------------------------------------------------- ERA5-Land + CHIRPS (decêndios)
c = le('clima').rename(columns={'colheita': 'safra'}).sort_values(['cod_ibge', 'safra', 'dec'])
c['w'] = np.select([c.dec <= 3, c.dec <= 9, c.dec <= 12], [1, 2, 3], 4)
De, Xe, _ = balanco(c.P.values.reshape(-1, 18), c.ETo.values.reshape(-1, 18))
c['DEF'], c['EXC'] = De.ravel(), Xe.ravel()
solo = larga(c.groupby(['cod_ibge', 'safra', 'w'])[['Usolo1', 'Usolo2', 'Usolo3']].mean(), 0)
AE = {'P': 'sum', 'dSeco': 'sum', 'ETo': 'sum', 'DEF': 'sum', 'EXC': 'sum', 'Tmax': 'mean', 'Tmin': 'mean',
      'TmaxAbs': 'max', 'dQuente': 'sum', 'Td': 'mean', 'Rg': 'sum'}
era = larga(c.groupby(['cod_ibge', 'safra', 'w']).agg(AE), 0).add_prefix('era_')


# ---------------------------------------------------------------- MODIS
def veg(prod, pre):
    v = le(prod).rename(columns={'colheita': 'safra'}).dropna(subset=['NDVI_mean'])
    v = v[v.NDVI_count / v.n_soja >= FRAC_MIN]
    v = v[v.NDVI_mean.between(0, 1) & v.EVI_mean.between(0, 1)]
    ini = pd.to_datetime(v.inicio)
    fim = ini + pd.Timedelta(days=15)
    v['data'] = ini + pd.Timedelta(days=8)
    v['w'] = np.where(fim >= pd.to_datetime((v.safra - 1).astype(str) + '-10-01'), fim.dt.month.map(JAN), np.nan)
    z = v.dropna(subset=['w']).astype({'w': int})
    g = z.groupby(['cod_ibge', 'safra', 'w']).agg(NDVImax=('NDVI_mean', 'max'), NDVImed=('NDVI_mean', 'mean'),
                                                  EVImax=('EVI_mean', 'max'), EVImed=('EVI_mean', 'mean'))
    return larga(g, 0).add_prefix(pre), v


vd, serie = veg('modis_defasada', '')
vm, _ = veg('modis_mesma', 'mesma_')
serie[['cod_ibge', 'safra', 'data', 'NDVI_mean', 'EVI_mean', 'n_soja']].to_csv(RES / 'veg_series.csv', index=False)
npix = serie.groupby('cod_ibge').n_soja.min().rename('pix_min')

# ---------------------------------------------------------------- alvo, estáticos e seleção
ibge = pd.read_csv(RAIZ / 'dados/ibge_1612_soja_pr.csv').rename(columns={'ano_colheita': 'safra', 'prod_kg_ha': 'prod'})
ibge = ibge[ibge.safra.between(2000, 2025)]
area = le('area').rename(columns={'colheita': 'safra'}).set_index(['cod_ibge', 'safra'])
mun = pd.read_csv(RAIZ / 'dados/municipios_pr.csv')[['cod_ibge', 'municipio', 'mesorregiao', 'microrregiao', 'latitude',
                                                     'longitude', 'altitude_m', 'argila_pct', 'areia_pct']]
cz = pd.read_csv(RAIZ / 'dados/gyga_cz_pr.csv')
n = ibge[ibge.safra >= 2001].groupby('cod_ibge').size().rename('n_safras')
sel = mun.set_index('cod_ibge').join(n).join(area.area_defasada.groupby('cod_ibge').median().rename('area_med')).join(npix)
sel['n_safras'] = sel.n_safras.fillna(0)
sel['ok'] = (sel.n_safras == 25) & (sel.area_med >= AREA_MIN)
sel.to_csv(RES / 'selecao.csv')
b = clima.loc[pd.IndexSlice[:, 2001:2025], :].join(solo).join(era).join(vd).join(vm).join(area).reset_index()
b = b.merge(ibge, on=['cod_ibge', 'safra']).merge(mun, on='cod_ibge').merge(cz, on='cod_ibge', how='left')
b = b[b.cod_ibge.isin(sel.index[sel.ok])]
b.to_csv(RES / 'base.csv', index=False)
print('municipios', b.cod_ibge.nunique(), 'linhas', len(b), 'colunas', b.shape[1])
print('descartados: safras incompletas', int((sel.n_safras < 25).sum()), '| area', int(((sel.n_safras == 25) & (sel.area_med < AREA_MIN)).sum()))
print('ausentes por preditor (max):', b.isna().sum().sort_values(ascending=False).head(6).to_dict())
