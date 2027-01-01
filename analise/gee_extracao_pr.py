"""Extração v2 no Google Earth Engine: 399 municípios do Paraná, por safra (colheita H = out/H-1 a mar/H).

Mudanças em relação a gee_extracao.py (revisão para a TAAC):
  - ETo de referência FAO-56 Penman-Monteith diária, por pixel, com ERA5-Land (a evaporação potencial do
    ERA5-Land fica só como ETp_era5, para comparação);
  - camada de solo de 28-100 cm; sem índice de área foliar (climatologia, não varia entre safras);
  - MODIS sobre duas máscaras de soja: a do ano da colheita (mesma) e a do ano anterior (defasada),
    que é a que existiria na data da previsão. O MapBiomas C10 termina em 2024: em 2025 as duas coincidem;
  - área de soja por ano do mapa; sem Landsat, que não trouxe ganho.
Saídas em cache: dados/gee_pr/<produto>_<H>.csv.
Uso: .venv/bin/python analise/gee_extracao_pr.py [H_ini H_fim]
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
OUT = RAIZ / 'dados/gee_pr'
OUT.mkdir(parents=True, exist_ok=True)
ee.Initialize(project='mapbiomas-brazil')
MB = 'projects/mapbiomas-public/assets/brazil/lulc/collection10/mapbiomas_brazil_collection10_integration_v2'
SOJA, ULTIMO_MAPA, N_GRUPOS = 39, 2024, 4


def decima(anel, max_pts=300):
    passo = max(1, len(anel) // max_pts)
    a = anel[::passo]
    return a + [a[0]] if a[-1] != a[0] else a


feats = []
for f in json.load(open(RAIZ / 'dados/malha_municipios_pr.geojson'))['features']:
    g = f['geometry']
    polis = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
    feats.append(ee.Feature(ee.Geometry.MultiPolygon([[decima(p[0])] for p in polis]),
                            {'cod_ibge': int(f['properties']['codarea'])}))
GRUPOS = [ee.FeatureCollection(feats[i::N_GRUPOS]) for i in range(N_GRUPOS)]


def decendios(H):
    out, k = [], 1
    for ano, mes in [(H - 1, 10), (H - 1, 11), (H - 1, 12), (H, 1), (H, 2), (H, 3)]:
        ini = ee.Date.fromYMD(ano, mes, 1)
        for d0, d1 in [(1, 11), (11, 21), (21, None)]:
            out.append((k, ee.Date.fromYMD(ano, mes, d0),
                        ee.Date.fromYMD(ano, mes, d1) if d1 else ini.advance(1, 'month')))
            k += 1
    return out


def baixa(fc, tent=4):
    for i in range(tent):
        try:
            return pd.DataFrame([ft['properties'] for ft in fc.getInfo()['features']])
        except Exception:
            if i == tent - 1:
                raise
            time.sleep(10 * 2 ** i)


def longo(df, ids=('cod_ibge',)):
    m = df.melt(id_vars=list(ids))
    m[['var', 'dec']] = m['variable'].str.extract(r'(.+)_d(\d+)$')
    o = m.pivot_table(index=[*ids, 'dec'], columns='var', values='value').reset_index()
    o['dec'] = o['dec'].astype(int)
    return o


# ---------------------------------------------------------------- clima
def eto_fao56(i):
    """ETo diária (mm) pela FAO-56, com G = 0 e vento de 10 m convertido para 2 m."""
    return i.expression(
        '(0.408*D*Rn + g*900/(T+273)*u2*(es-ea)) / (D + g*(1+0.34*u2))', {
            'T': i.select('temperature_2m').subtract(273.15),
            'D': i.expression('4098*0.6108*exp(17.27*T/(T+237.3))/((T+237.3)**2)',
                              {'T': i.select('temperature_2m').subtract(273.15)}),
            'Rn': i.select('surface_net_solar_radiation_sum').add(i.select('surface_net_thermal_radiation_sum')).divide(1e6),
            'g': i.select('surface_pressure').multiply(0.000665 / 1000),
            'u2': i.select('u_component_of_wind_10m').hypot(i.select('v_component_of_wind_10m')).multiply(0.748),
            'es': i.expression('0.3054*(exp(17.27*a/(a+237.3)) + exp(17.27*b/(b+237.3)))',
                               {'a': i.select('temperature_2m_max').subtract(273.15),
                                'b': i.select('temperature_2m_min').subtract(273.15)}),
            'ea': i.expression('0.6108*exp(17.27*d/(d+237.3))',
                               {'d': i.select('dewpoint_temperature_2m').subtract(273.15)}),
        }).max(0).rename('ETo')


def clima(H, grupo):
    era = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
    chi = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
    bandas = []
    for k, a, b in decendios(H):
        e, c = era.filterDate(a, b), chi.filterDate(a, b).select('precipitation')
        img = ee.Image.cat([
            e.select('temperature_2m').mean().subtract(273.15).rename('Tmed'),
            e.select('temperature_2m_max').mean().subtract(273.15).rename('Tmax'),
            e.select('temperature_2m_min').mean().subtract(273.15).rename('Tmin'),
            e.select('temperature_2m_max').max().subtract(273.15).rename('TmaxAbs'),
            e.select('temperature_2m_max').map(lambda i: i.gt(305.15)).sum().rename('dQuente'),
            e.select('dewpoint_temperature_2m').mean().subtract(273.15).rename('Td'),
            e.select('soil_temperature_level_1').mean().subtract(273.15).rename('Tsolo'),
            e.select('volumetric_soil_water_layer_1').mean().rename('Usolo1'),
            e.select('volumetric_soil_water_layer_2').mean().rename('Usolo2'),
            e.select('volumetric_soil_water_layer_3').mean().rename('Usolo3'),
            e.select('surface_solar_radiation_downwards_sum').sum().divide(1e6).rename('Rg'),
            e.select('surface_net_solar_radiation_sum').sum().divide(1e6).rename('Rns'),
            e.map(eto_fao56).sum().rename('ETo'),
            e.select('potential_evaporation_sum').sum().multiply(-1000).rename('ETp_era5'),
            e.select('total_evaporation_sum').sum().multiply(-1000).rename('ET'),
            c.sum().rename('P'),
            c.map(lambda i: i.lt(1)).sum().rename('dSeco')])
        bandas.append(img.rename(img.bandNames().map(lambda n: ee.String(n).cat(f'_d{k:02d}'))))
    return longo(baixa(ee.Image.cat(bandas).reduceRegions(grupo, ee.Reducer.mean(), 5000, tileScale=4)))


# ---------------------------------------------------------------- vegetação e área
def mapa(ano):
    return ee.Image(MB).select(f'classification_{min(ano, ULTIMO_MAPA)}').eq(SOJA)


RED = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)


def modis(ano_mapa):
    def f(H, grupo):
        proj = ee.Image(ee.ImageCollection('MODIS/061/MOD13Q1').first()).projection()
        soja = mapa(ano_mapa(H)).reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(proj).gte(0.5)
        col = (ee.ImageCollection('MODIS/061/MOD13Q1').map(lambda i: i.set('sat', 'MOD13Q1'))
               .merge(ee.ImageCollection('MODIS/061/MYD13Q1').map(lambda i: i.set('sat', 'MYD13Q1')))
               .filterDate(ee.Date.fromYMD(H - 1, 9, 23), ee.Date.fromYMD(H, 4, 1)))

        def red(img):
            v = (img.select(['NDVI', 'EVI']).multiply(0.0001)
                 .updateMask(img.select('SummaryQA').lte(1).And(soja)))
            return (v.reduceRegions(grupo, RED, 250, tileScale=4)
                    .map(lambda x: ee.Feature(None, x.toDictionary(x.propertyNames().remove('system:index')))
                         .set({'inicio': img.date().format('YYYY-MM-dd'), 'sensor': img.get('sat')})))
        d = baixa(col.map(red).flatten())
        t = baixa(soja.selfMask().reduceRegions(grupo, ee.Reducer.count(), 250, tileScale=4)
                  .map(lambda x: ee.Feature(None, {'cod_ibge': x.get('cod_ibge'), 'n_soja': x.get('count')})))
        return d.merge(t, on='cod_ibge', how='left')
    return f


def area(H, grupo):
    """Área de soja (ha) no mapa do ano da colheita e no do ano anterior."""
    img = ee.Image.cat([mapa(H).rename('area_mesma'), mapa(H - 1).rename('area_defasada')]) \
        .multiply(ee.Image.pixelArea()).divide(1e4)
    fc = img.reduceRegions(grupo, ee.Reducer.sum(), 30, tileScale=8)
    return baixa(fc.map(lambda x: ee.Feature(None, x.toDictionary(['cod_ibge', 'area_mesma', 'area_defasada']))))


PRODUTOS = {'clima': clima, 'modis_mesma': modis(lambda H: H), 'modis_defasada': modis(lambda H: H - 1), 'area': area}


def tarefa(arg):
    H, nome = arg
    arq = OUT / f'{nome}_{H}.csv'
    if arq.exists():
        return
    t = time.time()
    try:
        d = pd.concat([PRODUTOS[nome](H, g) for g in GRUPOS], ignore_index=True).assign(colheita=H)
        tmp = arq.with_suffix('.tmp'); d.to_csv(tmp, index=False); tmp.rename(arq)
        print(H, nome, d.shape, 'mun', d['cod_ibge'].nunique(), f'{time.time() - t:.0f}s', flush=True)
    except Exception as e:
        print(H, nome, 'ERRO', str(e)[:200], flush=True)


if __name__ == '__main__':
    h0, h1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2001, 2025)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(tarefa, [(H, p) for H in range(h0, h1 + 1) for p in PRODUTOS]))
