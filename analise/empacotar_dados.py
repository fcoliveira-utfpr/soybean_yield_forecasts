"""Monta os arquivos da release de dados em dist/ e o manifesto com sha256. Não envia nada.
Uso: .venv/bin/python analise/empacotar_dados.py"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIST = RAIZ / 'dist'; DIST.mkdir(exist_ok=True)
g = lambda p: sorted(RAIZ.glob(p))
PACOTES = {
    'gee_pr.zip': g('dados/gee_pr/*_20[0-9][0-9].csv'),
    'brdwgd_pr.zip': g('dados/brdwgd_pr/diario.parquet') + g('dados/brdwgd_pr/decendios.csv'),
    'natural_earth.zip': [p for p in g('dados/natural_earth/**/*') if p.is_file()],
    'base_pr.zip': [RAIZ / 'resultados/pr' / n for n in ('base.csv', 'veg_series.csv', 'bh_mensal.csv', 'clima_janelas_1992_2025.csv')],
    'oof_pr.zip': g('resultados/pr/oof/*.npz'),
}
if len(PACOTES['gee_pr.zip']) != 100:
    sys.exit(f"extração incompleta: {len(PACOTES['gee_pr.zip'])} de 100 arquivos")
falta = [str(p) for v in PACOTES.values() for p in v if not p.exists()]
if falta or not all(PACOTES.values()):
    sys.exit(f'faltam arquivos: {falta}')
man = {}
for nome, arqs in PACOTES.items():
    with zipfile.ZipFile(DIST / nome, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for a in arqs:
            z.write(a, a.relative_to(RAIZ))
    b = (DIST / nome).read_bytes()
    man[nome] = {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest(), 'arquivos': len(arqs)}
    print(nome, len(arqs), 'arquivos', round(len(b) / 1e6, 1), 'MB')
(DIST / 'manifesto.json').write_text(json.dumps(man, indent=1))
