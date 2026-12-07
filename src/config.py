from pathlib import Path
from spacy.lang.es.stop_words import STOP_WORDS as SPACY_ES_STOPWORDS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LEXICO_PATH = DATA_DIR / "lexico" / "lexico_polaridad.csv"
DATASET_PATH = BASE_DIR / "dataset_opiniones.csv"
FIGURES_DIR = BASE_DIR / "figures"
OUTPUTS_DIR = BASE_DIR / "outputs"

CSV_ENCODING = "utf-8"
RANDOM_STATE = 42

# Fase 1
ACCENT_NORMALIZATION = "strip_for_matching__original_for_display"
WORD_COUNT_CRITERION = "alphabetic_tokens_no_urls"
POLARITY_CANONICAL = {"positiva": "Positiva", "negativa": "Negativa", "neutra": "Neutra"}

# Fase 2
PRESERVED_NEGATIONS = frozenset({"no","ni","nunca","jamas","nada","nadie","tampoco","sin","ningun","ninguna","ninguno"})
PRESERVED_CONTRASTIVES = frozenset({"pero","sino","aunque","empero","mas"})
PRESERVED_INTENSIFIERS = frozenset({"muy","demasiado","bastante","poco","tan","tanto","mas","menos","excesivamente","extremadamente","sumamente","realmente","absolutamente","completamente"})
PRESERVED_SENTIMENT = PRESERVED_NEGATIONS | PRESERVED_CONTRASTIVES | PRESERVED_INTENSIFIERS
EXTRA_STOPWORDS_TFIDF = frozenset({"ser","estar","haber"})

# Fase 3
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 1
TFIDF_MAX_DF = 0.8
TFIDF_SUBLINEAR = True
TFIDF_TOP_N = 15
