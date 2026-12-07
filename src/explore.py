from __future__ import annotations
import pandas as pd
from src.config import CSV_ENCODING, OUTPUTS_DIR
from src.io_utils import load_dataset
from src.text_utils import count_words_alpha, count_words_split, normalize_polarity

def run_exploration(df: pd.DataFrame | None = None, save: bool = True) -> dict:
    if df is None:
        df = load_dataset()
    df = df.copy()
    df["polaridad_norm"] = df["polaridad_referencia"].map(normalize_polarity)
    df["n_words_alpha"] = df["comentario"].map(count_words_alpha)
    df["n_words_split"] = df["comentario"].map(count_words_split)

    print("===== FASE 1: EXPLORACIÓN =====")
    print(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
    print("Nulos:", {c: int(df[c].isna().sum()) for c in ["id","area","comentario","polaridad_referencia"]})
    print("\nConteo por área:")
    for a, n in df["area"].value_counts().items():
        print(f"  {a:<26} {n:>3}  ({n/len(df):.1%})")
    print("\nConteo por polaridad:")
    for p, n in df["polaridad_norm"].value_counts().items():
        print(f"  {p:<10} {n:>3}  ({n/len(df):.1%})")
    w = df["n_words_alpha"]
    print(f"\nLongitud (tokens alfabéticos): media={w.mean():.2f} mediana={w.median():.1f} min={int(w.min())} max={int(w.max())}")
    print(f"[sensibilidad] split(): media={df['n_words_split'].mean():.2f}")

    if save:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        ct = pd.crosstab(df["area"], df["polaridad_norm"])
        ct.to_csv(OUTPUTS_DIR / "exploracion_area_polaridad.csv", encoding=CSV_ENCODING)
        print(f"Tablas → {OUTPUTS_DIR}/")
    return {"df": df}

if __name__ == "__main__":
    run_exploration()
