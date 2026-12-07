from __future__ import annotations
import pandas as pd
from src.config import CSV_ENCODING, LEXICO_PATH, OUTPUTS_DIR, PRESERVED_NEGATIONS, PRESERVED_INTENSIFIERS, PRESERVED_CONTRASTIVES
from src.io_utils import load_dataset
from src.preprocess import run_preprocessing
from src.text_utils import strip_accents

TAU = 0.20
NEGATION_WINDOW = 3
ATTENUATORS = frozenset({"poco","apenas","escaso"})

_DEFAULT_LEXICON = {
    "general": {
        "pos": {"bueno":1,"excelente":2,"facil":1,"disponible":1,"intuitivo":1,"comodo":1,"seguro":1,"funcional":1,"amable":1,"disposicion":1,"calidad":2,"puntual":1,"cumplir":1,"motivar":1,"fomentar":1,"dominio":2,"claridad":1,"practico":1,"actualizado":1,"limpio":1,"silencioso":1,"accesible":1,"util":1,"eficiente":1,"resolver":1,"orientar":1,"acompanamiento":1,"retroalimentacion":1,"ayudar":1,"gustar":1,"enriquecer":1,"dinamico":1,"participativo":1,"paciencia":1,"claro":1,"entender":1,"responder":1,"saber":1,"rapido":1},
        "neg": {"malo":1,"pesimo":2,"frustrante":2,"problema":1,"error":1,"fallo":1,"fallar":1,"faltar":1,"dificil":1,"confuso":1,"contradictorio":1,"desactualizado":1,"deteriorado":1,"incomodo":1,"lento":1,"inestable":1,"interrumpir":1,"demora":1,"retraso":1,"esperar":1,"ruido":1,"imposible":2,"insuficiente":1,"excesivo":1,"inaceptable":2,"inutil":2,"inconveniente":1,"confundir":1,"nadie":1,"urgente":1},
    },
    "docencia": {"pos": {}, "neg": {}},
    "plataforma": {"pos": {"funcionar":1,"actualizacion":1}, "neg": {"caer":1,"cargar":1,"limite":1,"infinitamente":2}},
    "infraestructura": {"pos": {"climatizacion":1,"iluminacion":1,"limpieza":1,"mantenimiento":1}, "neg": {}},
    "biblioteca": {"pos": {"coleccion":1,"catalogo":1,"digital":1,"reservar":1}, "neg": {}},
    "administrativa": {"pos": {"atender":1}, "neg": {}},
}

def load_lexicon():
    merged = {}
    for dom, d in _DEFAULT_LEXICON.items():
        for lemma, w in d["pos"].items():
            merged[strip_accents(lemma)] = (+1, float(w))
        for lemma, w in d["neg"].items():
            merged[strip_accents(lemma)] = (-1, float(w))
    if LEXICO_PATH.exists():
        extra = pd.read_csv(LEXICO_PATH, encoding=CSV_ENCODING)
        for _, r in extra.iterrows():
            sign = +1 if str(r["polaridad"]).strip().lower().startswith("pos") else -1
            merged[strip_accents(str(r["lemma"]))] = (sign, float(r["peso"]))
    return merged

def _classify(score, tau=TAU):
    if score >= tau: return "Positiva"
    if score <= -tau: return "Negativa"
    return "Neutra"

def score_text(tokens, lexicon):
    pos = neg = 0.0
    active_neg = 0
    multiplier = 1.0
    for t in tokens:
        if t in PRESERVED_CONTRASTIVES:
            active_neg = 0; multiplier = 1.0; continue
        if t in PRESERVED_NEGATIONS:
            active_neg = NEGATION_WINDOW; continue
        if t in PRESERVED_INTENSIFIERS:
            multiplier = 1.5; continue
        if t in ATTENUATORS:
            multiplier = -0.5; continue
        if t in lexicon:
            sign, weight = lexicon[t]
            weighted = sign * weight * multiplier
            if active_neg > 0:
                weighted = -weighted; active_neg = 0
            if weighted > 0: pos += weighted
            else: neg += abs(weighted)
            multiplier = 1.0
        else:
            multiplier = 1.0
        if active_neg > 0: active_neg -= 1
    return pos, neg

def classify_row(tokens, lexicon):
    pos, neg = score_text(tokens, lexicon)
    total = pos + neg
    score = (pos - neg) / total if total > 0 else 0.0
    return {"pos": pos, "neg": neg, "score": score, "calculado": _classify(score)}

def run_sentiment(df=None, save=True):
    if df is None:
        df = run_preprocessing(load_dataset(), save=False)
    lex = load_lexicon()
    rows = []
    for _, r in df.iterrows():
        s = classify_row(str(r["texto_sentimiento"]).split(), lex)
        rows.append({"id": int(r["id"]), "area": r["area"], "comentario": r["comentario"],
                     "polaridad_referencia": r["polaridad_referencia"],
                     "calculado": s["calculado"], "pos": s["pos"], "neg": s["neg"], "score": round(s["score"],4),
                     "tokens_sent": r["texto_sentimiento"]})
    out = pd.DataFrame(rows)
    print("===== FASE 4: SENTIMIENTO POR LÉXICO =====")
    print(f"τ={TAU} | ventana={NEGATION_WINDOW} | léxico={len(lex)} lemas")
    cm = pd.crosstab(out["polaridad_referencia"], out["calculado"]).reindex(
        index=["Positiva","Negativa","Neutra"], columns=["Positiva","Negativa","Neutra"], fill_value=0)
    print("\nMatriz de confusión:\n", cm.to_string())
    ok = (out["polaridad_referencia"] == out["calculado"]).sum()
    print(f"\nAciertos: {ok}/{len(out)} = {ok/len(out):.1%}")
    dis = out[out["polaridad_referencia"] != out["calculado"]]
    print(f"\nDesacuerdos ({len(dis)}):")
    print(dis[["id","area","comentario","polaridad_referencia","calculado","pos","neg","score"]].to_string(index=False))
    if save:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(OUTPUTS_DIR / "sentimiento_resultados.csv", index=False, encoding=CSV_ENCODING)
        dis.to_csv(OUTPUTS_DIR / "sentimiento_desacuerdos.csv", index=False, encoding=CSV_ENCODING)
        cm.to_csv(OUTPUTS_DIR / "matriz_confusion.csv", encoding=CSV_ENCODING)
        print(f"Resultados → {OUTPUTS_DIR}/")
    return out

if __name__ == "__main__":
    run_sentiment()
