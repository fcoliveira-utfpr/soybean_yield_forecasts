"""Chuva e ETo municipais (BR-DWGD, ERA5-Land/CHIRPS) contra as 26 estações automáticas do INMET no Paraná, out-mar, 2007-2023.
Dados mensais das estações: repositório climate_parana (Oliveira et al., 2026, doi 10.1007/s00704-026-06796-6).
O BR-DWGD usa estações do INMET na interpolação: a comparação não é independente para ele.
Saída: resultados/pr/validacao_inmet.csv"""
import json
import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from importlib import import_module
import sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / 'resultados/pr'
import glob
from dados_release import garante
garante('gee_pr', 'base_pr')
o = pd.read_csv(RAIZ / 'dados/inmet/inmet_pr_mensal.csv')
pol = [(int(f['properties']['codarea']), shape(f['geometry'])) for f in json.load(open(RAIZ / 'dados/malha_municipios_pr.geojson'))['features']]
est = o.drop_duplicates('codigo')[['codigo', 'latitude', 'longitude']]
est['cod_ibge'] = [min(pol, key=lambda q: q[1].distance(Point(x, y)))[0] for y, x in zip(est.latitude, est.longitude)]
o = o.merge(est[['codigo', 'cod_ibge']], on='codigo')
o = o[o.mes.isin([10, 11, 12, 1, 2, 3])]
br = pd.read_csv(RES / 'bh_mensal.csv')[['cod_ibge', 'ano', 'mes', 'P', 'ETo', 'Tmax', 'Tmin']]
c = pd.concat([pd.read_csv(a) for a in glob.glob(str(RAIZ / 'dados/gee_pr/clima_*.csv'))])
c['mes'] = (((c.dec - 1) // 3 + 9) % 12) + 1
c['ano'] = c.colheita - (c.mes >= 10)
er = c.groupby(['cod_ibge', 'ano', 'mes']).agg(P=('P', 'sum'), ETo=('ETo', 'sum'), ETp_era5=('ETp_era5', 'sum'),
                                               Tmax=('Tmax', 'mean'), Tmin=('Tmin', 'mean')).reset_index()
r = []
for nome, d in [('BR-DWGD', br), ('ERA5-Land/CHIRPS', er)]:
    m = o.merge(d, on=['cod_ibge', 'ano', 'mes'])
    for v, ob, ok in [('P', 'pr', 'valido_pr'), ('ETo', 'eto', 'valido_eto'), ('ETp_era5', 'eto', 'valido_eto'),
                      ('Tmax', 'tmax', 'valido_temp'), ('Tmin', 'tmin', 'valido_temp')]:
        if v not in m:
            continue
        x = m[(m[ok] == 1)].dropna(subset=[ob, v]) if v in m else None
        a, p = x[ob].values, x[v].values
        r.append(dict(fonte=nome, variavel=v, estacoes=x.codigo.nunique(), n=len(x), media_obs=a.mean(), media=p.mean(),
                      vies=(p - a).mean(), pbias=100 * (p - a).sum() / a.sum(), rmse=((p - a) ** 2).mean() ** .5,
                      r=np.corrcoef(a, p)[0, 1], nse=1 - ((p - a) ** 2).sum() / ((a - a.mean()) ** 2).sum()))
r = pd.DataFrame(r); r.to_csv(RES / 'validacao_inmet.csv', index=False); print(r.round(2).to_string())
