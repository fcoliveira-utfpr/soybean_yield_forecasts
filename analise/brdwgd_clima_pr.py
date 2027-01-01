"""Clima municipal do Paraná com o BR-DWGD (Xavier et al., 2022; versão v_3.2.4), pela biblioteca brdwgd.

Média das células de 0,1 grau ponderada pela fração dentro do município e pelo cosseno da latitude, igual a
brdwgd.serie_area, mas lendo os blocos de 2 graus uma vez só para os 399 municípios.
Saídas em dados/brdwgd_pr/:
  diario.parquet     cod_ibge, data, pr, Tmax, Tmin, Rs, RH, u2, ET (1991-2025)
  decendios.csv      safra (ano da colheita) x decêndio 1-18 (out a mar), mesmas convenções de gee_extracao_pr.py
Uso: .venv/bin/python analise/brdwgd_clima_pr.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from brdwgd import api, areas, config, download, grade

OUT = Path(__file__).resolve().parents[1] / 'dados/brdwgd_pr'
OUT.mkdir(parents=True, exist_ok=True)
VARS = ['pr', 'Tmax', 'Tmin', 'Rs', 'RH', 'u2', 'ET']
T0, T1 = '1991-01-01', '2025-12-31'

cods = areas.municipios('PR').cod_ibge.astype(int).tolist()
mun = {c: areas.area('municipio', c) for c in cods}
celulas = sorted({(int(a), int(b)) for m in mun.values() for a, b in zip(m.i, m.j)})
pos = {c: k for k, c in enumerate(celulas)}
lat = grade.coords()[0]
W = np.zeros((len(cods), len(celulas)))
for r, c in enumerate(cods):
    m = mun[c]
    for a, b, f in zip(m.i, m.j, m.frac):
        W[r, pos[(int(a), int(b))]] += f * np.cos(np.radians(lat[a]))
print(len(cods), 'municipios', len(celulas), 'celulas', flush=True)



def le_celulas(v):
    """(célula, dia) lendo cada bloco de 2 graus inteiro."""
    x, datas, N = None, None, config.TILE
    for r, c in sorted({(a // N, b // N) for a, b in celulas}):
        da = api._abrir(download.arquivo(config.tag_tiles(v), f'{v}_r{r:02d}_c{c:02d}.nc'), v).sel(time=slice(T0, T1))
        datas = pd.DatetimeIndex(da.time.values)
        a_ = api._decodificar(da.transpose('time', 'lat', 'lon'))
        if x is None:
            x = np.full((len(celulas), len(datas)), np.nan, 'float32')
        for a, b in celulas:
            if a // N == r and b // N == c:
                x[pos[(a, b)]] = a_[:, a - r * N, b - c * N]
        da.close()
    return x, datas


serie = {}
for v in VARS:
    x, datas = le_celulas(v)
    ok = np.isfinite(x)
    serie[v] = ((W @ np.where(ok, x, 0)) / (W @ ok)).astype('float32')
    print(v, x.shape, 'celulas-dia sem dado:', int((~ok).sum()), flush=True)

n = len(datas)
d = pd.DataFrame({'cod_ibge': np.repeat(cods, n), 'data': np.tile(datas, len(cods)),
                  **{v: serie[v].ravel() for v in VARS}})
d.to_parquet(OUT / 'diario.parquet', index=False)

mes, dia = d.data.dt.month, d.data.dt.day
s = d[mes.isin([10, 11, 12, 1, 2, 3])].copy()
mes, dia = s.data.dt.month, s.data.dt.day
s['safra'] = s.data.dt.year + (mes >= 10)
s['dec'] = ((mes - 10) % 12) * 3 + np.minimum((dia - 1) // 10, 2) + 1
s['Tmed'] = (s.Tmax + s.Tmin) / 2
s['dQuente'], s['dSeco'] = (s.Tmax > 32).astype(int), (s.pr < 1).astype(int)
g = s.groupby(['cod_ibge', 'safra', 'dec'])
o = g.agg(Tmed=('Tmed', 'mean'), Tmax=('Tmax', 'mean'), Tmin=('Tmin', 'mean'), TmaxAbs=('Tmax', 'max'),
          dQuente=('dQuente', 'sum'), UR=('RH', 'mean'), u2=('u2', 'mean'), Rg=('Rs', 'sum'),
          ETo=('ET', 'sum'), P=('pr', 'sum'), dSeco=('dSeco', 'sum'), n_dias=('pr', 'count')).reset_index()
o = o[o.safra.between(1992, 2025)]
o.round(4).to_csv(OUT / 'decendios.csv', index=False)
print(o.shape, 'nulos', int(o.isna().sum().sum()), 'dias por decendio', o.n_dias.min(), o.n_dias.max())
