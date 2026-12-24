"""Sentiment analysis of internship feedback.

pip install pandas scikit-learn transformers torch
python intern_sentiment.py feedback.csv [--transformer]

CSV columns: feedback, and either sentiment (positive/negative) or rating (1-5).
Without a CSV, a small made-up demo set is used.
"""
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

AREAS = {
    "Mentorship": r"mentor|supervisor|guidance|feedback|support",
    "Work quality": r"task|project|work|assignment",
    "Learning": r"learn|training|skill|workshop",
    "Communication": r"communicat|meeting|instruction|update",
    "Pay": r"stipend|paid|pay|salary",
    "Schedule": r"hours|deadline|schedule|workload|timing",
    "Onboarding": r"onboard|orientation|setup",
}

DEMO = [
    ("My mentor gave great guidance every week", 1),
    ("I learned useful skills from the training", 1),
    ("The project was interesting and meaningful", 1),
    ("Team meetings were clear and helpful", 1),
    ("Flexible hours made the internship enjoyable", 1),
    ("Onboarding was smooth and welcoming", 1),
    ("Supportive supervisor and friendly team", 1),
    ("Excellent workshops, I gained confidence", 1),
    ("The stipend was fair and paid on time", 1),
    ("I enjoyed working on real tasks", 1),
    ("My mentor was rarely available", 0),
    ("There was no proper training", 0),
    ("The tasks were boring and repetitive", 0),
    ("Poor communication and confusing instructions", 0),
    ("Deadlines were unrealistic and stressful", 0),
    ("Onboarding was disorganized and slow", 0),
    ("I received no feedback from my supervisor", 0),
    ("The stipend was too low and always late", 0),
    ("Long hours and a heavy workload", 0),
    ("I did not learn anything new", 0),
]


def load(path):
    if not path:
        print("DEMO DATA: results are illustrative only.\n")
        return pd.DataFrame(DEMO, columns=["feedback", "label"])
    df = pd.read_csv(path).dropna(subset=["feedback"])
    if "sentiment" in df:
        df["label"] = df["sentiment"].str.strip().str.lower().map(
            {"positive": 1, "negative": 0})
    else:  # 3-star ratings are treated as neutral and dropped
        df["label"] = df["rating"].map({1: 0, 2: 0, 4: 1, 5: 1})
    df = df.dropna(subset=["label"])
    return df.astype({"label": int}).reset_index(drop=True)


def logistic(df):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    folds = min(5, df["label"].value_counts().min())
    cv = StratifiedKFold(folds, shuffle=True, random_state=42)
    return cross_val_predict(model, df["feedback"], df["label"], cv=cv)


def transformer(texts):
    from transformers import pipeline
    clf = pipeline("sentiment-analysis",
                   model="distilbert-base-uncased-finetuned-sst-2-english")
    return [int(r["label"] == "POSITIVE")
            for r in clf(list(texts), truncation=True)]


def report(name, true, pred):
    print(f"=== {name} ===")
    print(classification_report(true, pred, labels=[0, 1],
                                target_names=["negative", "positive"],
                                zero_division=0))


def improvement_areas(df, pred):
    rows = []
    for area, pattern in AREAS.items():
        hit = df["feedback"].str.contains(rf"\b(?:{pattern})", flags=re.I)
        if hit.any():
            neg = int((pred[hit] == 0).sum())
            rows.append((area, int(hit.sum()), neg,
                         round(100 * neg / hit.sum())))
    out = pd.DataFrame(rows, columns=["area", "mentions", "negative", "negative_%"])
    return out.sort_values(["negative", "negative_%"], ascending=False)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    df = load(args[0] if args else None)
    pred = pd.Series(logistic(df), index=df.index)
    report("Logistic Regression (cross-validated)", df["label"], pred)

    if "--transformer" in sys.argv:
        pred = pd.Series(transformer(df["feedback"]), index=df.index)
        report("DistilBERT (pretrained)", df["label"], pred)

    areas = improvement_areas(df, pred)
    print("Areas to improve (most negative first):")
    print(areas.to_string(index=False))
    areas.to_csv("improvement_areas.csv", index=False)