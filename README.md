# Análisis NLP de opiniones estudiantiles 

Pipeline de Procesamiento de Lenguaje Natural sobre 60 comentarios de encuestas
universitarias (docencia, plataforma virtual, infraestructura, biblioteca y
atención administrativa). Sin modelos supervisados.

## Estructura
- `dataset_opiniones.csv` — datos originales.
- `src/` — pipeline en cuatro fases (exploración, preprocesamiento, TF-IDF, sentimiento).
- `figures/` — gráficos generados.
- `outputs/` — tablas de resultados.

## Ejecución en GitHub Codespaces
```bash
bash scripts/setup.sh
python -m src.main

