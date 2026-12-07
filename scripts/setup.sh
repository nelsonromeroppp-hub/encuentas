#!/usr/bin/env bash
set -euo pipefail
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download es_core_news_sm
python -m spacy validate
echo "Entorno listo."
