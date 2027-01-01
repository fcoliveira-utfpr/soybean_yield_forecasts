"""Dados pesados do projeto: ficam na release do GitHub e são baixados pelo código quando faltam no disco.

Nos scripts:  from dados_release import garante; garante('gee_pr', 'brdwgd_pr')
Baixar tudo:  python analise/dados_release.py
Cada pacote tem o sha256 conferido pelo manifesto da release. Arquivos que já existem não são sobrescritos.
"""
import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
URL = 'https://github.com/fcoliveira-utfpr/soybean_yield_forecasts/releases/download/dados-pr-v1/'
# padrão de arquivos e quantidade mínima que indicam o pacote completo no disco
PACOTES = {
    'gee_pr': ('dados/gee_pr/*_20[0-9][0-9].csv', 100),
    'brdwgd_pr': ('dados/brdwgd_pr/diario.parquet', 1),
    'natural_earth': ('dados/natural_earth/*/*.shp', 5),
    'base_pr': ('resultados/pr/base.csv', 1),
    'oof_pr': ('resultados/pr/oof/*.npz', 89),
}


def completo(nome):
    padrao, n = PACOTES[nome]
    return len(list(RAIZ.glob(padrao))) >= n


def baixa(nome, destino=RAIZ):
    """Baixa, confere e extrai um pacote em `destino`. Devolve o número de arquivos novos."""
    with urllib.request.urlopen(URL + 'manifesto.json', timeout=60) as r:
        esperado = json.load(r)[f'{nome}.zip']['sha256']
    destino = Path(destino).resolve()
    with tempfile.TemporaryFile() as tmp:
        h = hashlib.sha256()
        with urllib.request.urlopen(URL + f'{nome}.zip', timeout=120) as r:
            while bloco := r.read(1 << 20):
                h.update(bloco); tmp.write(bloco)
        if h.hexdigest() != esperado:
            raise IOError(f'{nome}.zip: sha256 não confere, tente de novo')
        with zipfile.ZipFile(tmp) as z:
            novos = [i for i in z.namelist() if not (destino / i).exists()]
            if any(not (destino / i).resolve().is_relative_to(destino) for i in novos):
                raise IOError(f'{nome}.zip: caminho fora do projeto')
            z.extractall(destino, novos)
    return len(novos)


def garante(*nomes):
    if 'PR_RES' in os.environ:
        return
    for n in nomes:
        if not completo(n):
            print(f'baixando {n} da release...', flush=True)
            baixa(n)


if __name__ == '__main__':
    garante(*PACOTES)
