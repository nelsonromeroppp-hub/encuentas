from src.explore import run_exploration
from src.preprocess import run_preprocessing
from src.tfidf_keywords import run_tfidf_negative
from src.frequency_by_area import run_frequency_by_area
from src.sentiment import run_sentiment

def main() -> None:
    run_exploration()
    df = run_preprocessing()
    run_tfidf_negative(df)
    run_frequency_by_area(df)
    run_sentiment(df)

if __name__ == "__main__":
    main()
