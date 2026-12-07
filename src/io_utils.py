import pandas as pd
from src.config import DATASET_PATH, CSV_ENCODING

def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH, encoding=CSV_ENCODING, dtype={"id": "int64"})
    for c in ["area", "comentario", "polaridad_referencia"]:
        df[c] = df[c].astype(str).str.strip()
    return df
