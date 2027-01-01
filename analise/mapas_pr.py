"""Mapas do Paraná com contexto do Natural Earth 1:10m (países, estados, oceano, rios e lagos) e malha municipal do IBGE."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import shapefile
import shapely
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
from shapely.geometry import box, shape

from dados_release import garante

garante('natural_earth')

RAIZ = Path(__file__).resolve().parents[1]
NE = RAIZ / 'dados/natural_earth'
TINTA, SUAVE, GRADE = '#191919', '#666666', '#e4e4e4'
TERRA, TERRA_PR, MAR, RIO = '#f3f2ee', '#e2e1dc', '#dbe7f1', '#8fb2cf'
EXT = (-55.0, -47.6, -27.0, -22.1)
plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'axes.edgecolor': '#999999', 'axes.linewidth': 0.6, 'axes.labelcolor': TINTA, 'xtick.color': SUAVE,
                     'ytick.color': SUAVE, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'axes.titlesize': 8.5,
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})


def _path(g):
    v, c = [], []
    for p in (g.geoms if hasattr(g, 'geoms') else [g]):
        if p.geom_type != 'Polygon': continue
        for r in [p.exterior, *p.interiors]:
            xy = np.asarray(r.coords)[:, :2]
            v.append(xy); c += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    return MPath(np.vstack(v), c) if v else None


_mem = {}
def ne(camada, ext, filtro=None):
    k = (camada, ext, str(filtro))
    if k not in _mem:
        bx = box(ext[0], ext[2], ext[1], ext[3]); out = []
        for sr in shapefile.Reader(str(NE / camada / f'{camada}.shp'), encoding='utf-8').iterShapeRecords(bbox=[ext[0], ext[2], ext[1], ext[3]]):
            r = sr.record.as_dict()
            if filtro and not filtro(r): continue
            g = shapely.make_valid(shape(sr.shape.__geo_interface__)).intersection(bx)
            if not g.is_empty: out.append((r, g))
        _mem[k] = out
    return _mem[k]


MALHA = {int(f['properties']['codarea']): shapely.make_valid(shape(f['geometry']))
         for f in json.load(open(RAIZ / 'dados/malha_municipios_pr.geojson'))['features']}
PR = shapely.union_all([g.buffer(0.004) for g in MALHA.values()]).buffer(-0.004)


def poligonos(ax, gs, **k):
    ps = [PathPatch(_path(g)) for g in gs if _path(g) is not None]
    return ax.add_collection(PatchCollection(ps, match_original=False, **k))


def linhas(ax, gs, **k):
    seg = []
    for g in gs:
        for p in (g.geoms if hasattr(g, 'geoms') else [g]):
            if p.geom_type == 'LineString': seg.append(np.asarray(p.coords)[:, :2])
            elif p.geom_type == 'Polygon': seg.append(np.asarray(p.exterior.coords)[:, :2])
    return ax.add_collection(LineCollection(seg, **k))


def dissolve(grupo):
    """grupo: {cod_ibge: chave} -> {chave: contorno}"""
    ch = {}
    for c, k in grupo.items(): ch.setdefault(k, []).append(MALHA[c].buffer(0.004))
    return {k: shapely.union_all(v).buffer(-0.004) for k, v in ch.items()}


def fundo(ax, ext=EXT, rios=True, eixos=True, rotulos=False):
    poligonos(ax, [g for _, g in ne('ne_10m_admin_0_countries', ext)], facecolor=TERRA, edgecolor='none', zorder=0)
    ax.set_facecolor(MAR)
    linhas(ax, [g for _, g in ne('ne_10m_admin_1_states_provinces', ext, lambda r: r['iso_a2'] == 'BR')], colors='#b9b7b0', linewidths=0.4, zorder=1)
    poligonos(ax, [PR], facecolor=TERRA_PR, edgecolor='none', zorder=1.5)
    if rios:
        poligonos(ax, [g for _, g in ne('ne_10m_lakes', ext)], facecolor=MAR, edgecolor=RIO, linewidth=0.3, zorder=3.2)
        linhas(ax, [g for _, g in ne('ne_10m_rivers_lake_centerlines', ext)], colors=RIO, linewidths=0.6, zorder=3.1)
    linhas(ax, [g for _, g in ne('ne_10m_admin_0_countries', ext)], colors='#77756e', linewidths=0.7, zorder=3.3)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect(1 / np.cos(np.deg2rad((ext[2] + ext[3]) / 2)))
    if eixos:
        ax.set_xticks(np.arange(-54, -47, 2)); ax.set_xticklabels([f'{-x}°W' for x in np.arange(-54, -47, 2)])
        ax.set_yticks([-26, -24]); ax.set_yticklabels(['26°S', '24°S'], rotation=90, va='center')
        ax.tick_params(labelsize=6.5, length=2)
    else:
        ax.set_xticks([]); ax.set_yticks([])


def coropletico(ax, valores, cmap, norm, contorno=None, sig=None):
    """valores: {cod_ibge: valor}. Municípios fora da análise ficam no cinza do estado."""
    ks = [k for k, v in valores.items() if np.isfinite(v)]
    pc = PatchCollection([PathPatch(_path(MALHA[k])) for k in ks], cmap=cmap, norm=norm, edgecolor='white', linewidth=0.12, zorder=2)
    pc.set_array(np.array([valores[k] for k in ks])); ax.add_collection(pc)
    if contorno: linhas(ax, contorno.values(), colors='#4a4a4a', linewidths=0.5, zorder=2.6)
    linhas(ax, [PR], colors='#333333', linewidths=0.7, zorder=2.7)
    if sig:
        p = np.array([MALHA[k].representative_point().coords[0] for k in sig])
        if len(p): ax.scatter(p[:, 0], p[:, 1], s=1.6, c=TINTA, lw=0, zorder=4)
    return pc


def escala(ax, km=100, x=0.70, y=0.06):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); la = y0 + y * (y1 - y0); lo = x0 + x * (x1 - x0)
    d = km / (111.32 * np.cos(np.deg2rad(la)))
    ax.plot([lo, lo + d], [la, la], color=TINTA, lw=1.4, solid_capstyle='butt', zorder=6)
    ax.text(lo + d / 2, la + 0.012 * (y1 - y0), f'{km} km', ha='center', va='bottom', fontsize=6.5, zorder=6)


def norte(ax, x=0.955, y=0.80):
    ax.annotate('N', xy=(x, y + 0.13), xytext=(x, y), xycoords='axes fraction', ha='center', va='center', fontsize=7.5,
                arrowprops=dict(arrowstyle='-|>', color=TINTA, lw=0.8, shrinkA=4, shrinkB=0), zorder=6)


def barra(fig, pc, ax, rotulo, **k):
    cb = fig.colorbar(pc, ax=ax, orientation='horizontal', fraction=0.045, pad=0.09, aspect=32, **k)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2); cb.set_label(rotulo, fontsize=7, color=TINTA)
    return cb
