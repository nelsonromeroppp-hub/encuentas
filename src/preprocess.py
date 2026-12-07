from __future__ import annotations
import spacy
from spacy.lang.es.stop_words import STOP_WORDS as SPACY_ES_STOPWORDS
import pandas as pd
from src.config import CSV_ENCODING, EXTRA_STOPWORDS_TFIDF, OUTPUTS_DIR, PRESERVED_SENTIMENT
from src.io_utils import load_dataset
from src.text_utils import remove_urls, strip_accents

_NLP = None
def get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("es_core_news_sm", disable=["ner", "parser"])
    return _NLP

STOPWORDS_TFIDF = frozenset(SPACY_ES_STOPWORDS) | EXTRA_STOPWORDS_TFIDF
STOPWORDS_SENTIMENT = STOPWORDS_TFIDF - PRESERVED_SENTIMENT

def _lemmas(doc):
    out = []
    for t in doc:
        if not t.is_alpha:
            continue
        l = t.lemma_.lower()
        if not l or not l.isalpha():
            continue
        out.append(strip_accents(l))
    return out

def preprocess_text(text: str, mode: str) -> str:
    if mode not in {"tfidf", "sentiment"}:
        raise ValueError(f"mode inválido: {mode}")
    clean = remove_urls(str(text)).lower()
    lemmas = _lemmas(get_nlp()(clean))
    stopset = STOPWORDS_TFIDF if mode == "tfidf" else STOPWORDS_SENTIMENT
    return " ".join(l for l in lemmas if l not in stopset)

def add_preprocessed_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["texto_tfidf"] = df["comentario"].map(lambda t: preprocess_text(t, "tfidf"))
    df["texto_sentimiento"] = df["comentario"].map(lambda t: preprocess_text(t, "sentiment"))
    return df

DIDACTIC_CASES = {12: "URL", 8: "negación", 31: "números", 4: "tildes", 11: "pero contrastivo"}

def build_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, label in DIDACTIC_CASES.items():
        r = df.loc[df["id"] == cid].iloc[0]
        rows.append({"caso": label, "id": cid, "original": r["comentario"],
                     "texto_tfidf": r["texto_tfidf"], "texto_sentimiento": r["texto_sentimiento"]})
    return pd.DataFrame(rows)

def run_preprocessing(df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    if df is None:
        df = load_dataset()
    df = add_preprocessed_columns(df)
    table = build_comparison_table(df)
    print("===== FASE 2: LIMPIEZA Y LEMATIZACIÓN =====")
    print(f"Stopwords TF-IDF: {len(STOPWORDS_TFIDF)} | Sentimiento: {len(STOPWORDS_SENTIMENT)} | Preservadas: {len(PRESERVED_SENTIMENT)}")
    print(f"Preservadas en spaCy: {sorted(PRESERVED_SENTIMENT & set(SPACY_ES_STOPWORDS))}")
    print("\nTabla de 5 casos didácticos:")
    for _, r in table.iterrows():
        print(f"\n[{r['caso']} | id={r['id']}]")
        print(f"  original : {r['original']}")
        print(f"  tfidf    : {r['texto_tfidf']}")
        print(f"  sentim.  : {r['texto_sentimiento']}")
    if save:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUTS_DIR / "comentarios_procesados.csv", index=False, encoding=CSV_ENCODING)
        table.to_csv(OUTPUTS_DIR / "tabla_comparativa_fase2.csv", index=False, encoding=CSV_ENCODING)
        print(f"\nGuardado en {OUTPUTS_DIR}/")
    return df

if __name__ == "__main__":
    run_preprocessing()
