from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from src.config import CSV_ENCODING, FIGURES_DIR, OUTPUTS_DIR
from src.io_utils import load_dataset
from src.preprocess import run_preprocessing

TOP_K = 5

def _top_terms_area(texts, k):
    vec = CountVectorizer(ngram_range=(1,1), min_df=1)
    X = vec.fit_transform(texts)
    counts = np.asarray(X.sum(axis=0)).ravel()
    df_area = np.asarray((X > 0).sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(counts)[::-1][:k]
    return terms[order], counts[order], df_area[order]

def plot_frequency_by_area(df, k=TOP_K, save_path=None):
    areas = sorted(df["area"].unique())
    fig, axes = plt.subplots(len(areas), 1, figsize=(10, 3*len(areas)))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, area in zip(axes, areas):
        sub = df.loc[df["area"]==area, "texto_tfidf"]; n = len(sub)
        terms, counts, df_a = _top_terms_area(sub, k)
        prop = df_a / n
        y = np.arange(len(terms))[::-1]
        ax.barh(y, prop, color="#2980b9")
        ax.set_yticks(y); ax.set_yticklabels(terms, fontsize=9)
        ax.set_xlim(0, 1.05); ax.set_xlabel("Fracción de comentarios del área")
        ax.set_title(f"{area} (n={n})", fontweight="bold")
        for yi, c, d, p in zip(y, counts, df_a, prop):
            ax.text(p+0.02, yi, f"{int(c)}× ({int(d)}/{n}, {p:.0%})", va="center", fontsize=8)
        for t, c, d, p in zip(terms, counts, df_a, prop):
            rows.append({"area": area, "n_area": n, "termino": t, "count_tokens": int(c),
                         "n_comentarios_con_termino": int(d), "proporcion": round(float(p),4)})
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)

def run_frequency_by_area(df=None, save=True):
    if df is None:
        df = run_preprocessing(load_dataset(), save=False)
    print("===== FASE 3b: FRECUENCIA POR ÁREA =====")
    path = FIGURES_DIR / "palabras_por_area.png" if save else None
    table = plot_frequency_by_area(df, save_path=path)
    if save:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(OUTPUTS_DIR / "palabras_por_area.csv", index=False, encoding=CSV_ENCODING)
        print(f"Figura → {FIGURES_DIR/'palabras_por_area.png'}")
    return table

if __name__ == "__main__":
    run_frequency_by_area()
