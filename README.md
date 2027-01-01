# 🌱 Climatic predictability of soybean yield shortfalls in Paraná, Brazil

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-data-34A853?logo=googleearth&logoColor=white)
![Weather](https://img.shields.io/badge/weather-BR--DWGD%20%C2%B7%20ERA5--Land%20%C2%B7%20CHIRPS-0e75b6)
![Yield](https://img.shields.io/badge/yield-IBGE%2FPAM-6c757d)
![Status](https://img.shields.io/badge/article-in%20preparation-orange)

Code and data of an article in preparation. The study forecasts the **soybean yield of 304 municipalities of Paraná,
Brazil, for the harvests of 2001 to 2025** (7,600 municipality-season records) at four dates of the season, and asks how
much of the yield shortfalls can be anticipated from weather, soil water balance, vegetation indices and ENSO when
the season, and not the municipality, is the unit of information.

It extends the undergraduate thesis of Julia Tluszcz (UTFPR Medianeira, 2025) and a first version restricted to 49
municipalities of western Paraná, whose scripts (`00` to `07`) and results are kept in this repository.

**Authors**
- Julia Tluszcz, Universidade Tecnológica Federal do Paraná (UTFPR), Medianeira
- Pedro Luiz de Paula Filho, UTFPR, Medianeira
- Fabrício Correia de Oliveira, UTFPR, Santa Helena (corresponding author)
- Maria Laura Alegre de Souza Garcia, UTFPR, Medianeira

## 🔎 Key findings

Skill is the fraction of the mean squared error of the municipal trend that the forecast removes, with 95% intervals
from a bootstrap of whole seasons.

| | Result |
|---|---|
| **Dependence** | The first spatial mode holds 63% of the variance of yield anomalies. The 7,600 records are equivalent to about 53 independent observations. |
| **Validation** | LightGBM reaches a skill of 0.66 under random splits **even when yields are paired with the weather of the following season**, and −0.33 when whole seasons are withheld. |
| **Skill by date** | Season-out skill of 0.03 at the end of October, 0.13 at the end of December, 0.33 (0.03 to 0.53) in early February and 0.42 (0.18 to 0.58) at the end of March. Rolling origin, 2008 to 2025: 0.22 (−0.16 to 0.45) in early February and 0.39 (0.11 to 0.57) at the end of March. |
| **Dependence on 2022** | Without the 2022 harvest, the early-February skill falls to 0.18 (season out) and 0.03 (rolling origin). |
| **Where** | Skill is positive in the warm and drier west and north and negative in the cool southern and eastern plateaus. |
| **ENSO** | Changes November to December rainfall and water deficit in almost all municipalities, but yield in none (FDR 10%), and adds no skill. |
| **Intervals** | 90% intervals that assume independent municipal errors cover the state mean yield in 4 of 25 seasons. Intervals with the season as the unit cover 23 of 25. |

<p align="center"><img src="figuras/pr/fig_quebras.png" width="95%"><br>
<em>Water deficit, observed yield anomaly and early-February forecast in the six seasons with the most widespread shortfalls.</em></p>

<p align="center"><img src="figuras/pr/fig_antecedencia.png" width="80%"><br>
<em>Skill by forecast date and predictor group, leave-one-season-out and rolling origin.</em></p>

## ▶️ Reproducing the study

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python analise/dados_release.py      # downloads the heavy files from the release (sha256 checked)
bash analise/rodar_pr.sh                       # all analyses and figures, about 1 h
```

The scripts also download the files they need when they are missing. To rebuild the data from the sources, run
`analise/gee_extracao_pr.py 2001 2025` (authenticated Earth Engine project) and `analise/brdwgd_clima_pr.py`.

| Script in `analise/` | Content |
|---|---|
| `gee_extracao_pr.py`, `brdwgd_clima_pr.py` | extraction of MODIS, ERA5-Land, CHIRPS, MapBiomas and BR-DWGD by municipality |
| `11_base_pr.py`, `12_validacao_clima.py` | panel, daily soil water balance, check of the weather data against 26 INMET stations |
| `13_esquemas_modelos.py` | four validation schemes, four models and the negative control |
| `14_previsoes_aninhadas.py`, `15_risco.py` | forecasts by date with nested calibration, shortfall probabilities and intervals |
| `16_sensibilidade.py`, `17_clima.py`, `19_complementos.py` | sensitivity, transfer between regions, EOF, ENSO, water deficit, trends, paired contrasts |
| `18_figuras.py`, `mapas_pr.py` | figures, with Natural Earth base map |
| `dados_release.py`, `empacotar_dados.py` | download and packaging of the release files |

Light results are in `resultados/pr/` and figures in `figuras/pr/`. Heavy files are in the release
[`dados-pr-v1`](https://github.com/fcoliveira-utfpr/soybean_yield_forecasts/releases/tag/dados-pr-v1).
Folder and script names are in Portuguese. The manuscript is not part of this repository.

## 📚 Data sources

| Data | Source | Use |
|---|---|---|
| Soybean yield | IBGE, Municipal Agricultural Production, table 1612 | target (kg ha⁻¹) |
| Weather | BR-DWGD 3.2.4 (Xavier et al., 2022) | main weather predictors, soil water balance |
| Weather, near real time | ERA5-Land and CHIRPS | soil water content, alternative weather set |
| NDVI, EVI | MODIS MOD13Q1 and MYD13Q1, collection 6.1 | vegetation predictors |
| Soybean mask | MapBiomas Collection 10 | mask of the previous year, soybean area |
| ENSO | NOAA CPC Oceanic Niño Index | predictability test |
| Climate zones | Global Yield Gap Atlas | partial pooling, regional analyses |
| Stations | INMET, 26 automatic stations | check of the weather data |
| Base map | Natural Earth | maps |

## 📄 Citation

The article is in preparation. Until it is published, please cite this repository and the thesis:

> Tluszcz J (2025) Modelos de regressão aplicados a dados climatológicos de reanálise e índices vegetativos
> para predição de produtividade da soja. Undergraduate thesis, Universidade Tecnológica Federal do Paraná,
> Medianeira.
