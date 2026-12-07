from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import (CSV_ENCODING, FIGURES_DIR, OUTPUTS_DIR,
    TFIDF_MAX_DF, TFIDF_MIN_DF, TFIDF_NGRAM_RANGE, TFIDF_SUBLINEAR, TFIDF_TOP_N)
from src.io_utils import load_dataset
from src.preprocess import run_preprocessing

def get_negative_subset(df):
    return df.loc[df["polaridad_referencia"].str.strip().str.lower().eq("negativa")].copy()

def fit_tfidf(texts):
    vec = TfidfVectorizer(ngram_range=TFIDF_NGRAM_RANGE, min_df=TFIDF_MIN_DF,
                          max_df=TFIDF_MAX_DF, sublinear_tf=TFIDF_SUBLINEAR, norm="l2")
    return vec, vec.fit_transform(texts)

def top_terms(vec, X, top_n=TFIDF_TOP_N):
    scores = np.asarray(X.mean(axis=0)).ravel()
    n_docs = np.asarray((X > 0).sum(axis=0)).ravel()
    t = pd.DataFrame({"termino": vec.get_feature_names_out(), "score": scores, "n_docs": n_docs})
    t["es_bigrama"] = t["termino"].str.contains(" ")
    return t.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)

def plot_top_terms(table, path, n_docs):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.5, 1]})
    t = table.iloc[::-1]
    colors = ["#c0392b" if b else "#2c3e50" for b in t["es_bigrama"]]
    axL.barh(t["termino"], t["score"], color=colors)
    axL.set_xlabel(f"TF-IDF medio — negativos (n={n_docs})")
    axL.set_title("Top 15 (unigramas + bigramas) por TF-IDF medio")
    for i, (s, n, b) in enumerate(zip(t["score"], t["n_docs"], t["es_bigrama"])):
        axL.text(s, i, f"  df={int(n)}" + (" [bi]" if b else ""), va="center", fontsize=8)
    from matplotlib.patches import Patch
    axL.legend(handles=[Patch(color="#2c3e50", label="unigrama"), Patch(color="#c0392b", label="bigrama")], loc="lower right", fontsize=9)
    big = table.loc[table["es_bigrama"]].head(5).iloc[::-1]
    if len(big) == 0:
        axR.text(0.5, 0.5, "Sin bigramas en el vocabulario", ha="center", va="center", transform=axR.transAxes)
        axR.set_axis_off()
    else:
        axR.barh(big["termino"], big["score"], color="#c0392b")
        axR.set_xlabel("TF-IDF medio"); axR.set_title("Top 5 bigramas (mismo vectorizador)")
        for i, (s, n) in enumerate(zip(big["score"], big["n_docs"])):
            axR.text(s, i, f"  df={int(n)}", va="center", fontsize=8)
    fig.suptitle("TF-IDF promedia por documento; los bigramas informativos son únicos y se muestran aparte.", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)

def run_tfidf_negative(df=None, save=True):
    if df is None:
        df = run_preprocessing(load_dataset(), save=False)
    neg = get_negative_subset(df); n = len(neg)
    print(f"===== FASE 3a: TF-IDF NEGATIVOS (n={n}) =====")
    vec, X = fit_tfidf(neg["texto_tfidf"].tolist())
    table = top_terms(vec, X)
    nbi = int(table["es_bigrama"].sum())
    print(f"Top {TFIDF_TOP_N}: {nbi} bigramas, {TFIDF_TOP_N-nbi} unigramas")
    print(table[["termino","score","n_docs","es_bigrama"]].to_string(index=False))
    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True); OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        plot_top_terms(table, FIGURES_DIR / "top15_negativos.png", n)
        table.to_csv(OUTPUTS_DIR / "top15_negativos.csv", index=False, encoding=CSV_ENCODING)
        print(f"Figura → {FIGURES_DIR/'top15_negativos.png'}")
    return table, vec, X

if __name__ == "__main__":
    run_tfidf_negative()
