# Sentiment Analysis of Internship Feedback

Classifies feedback as positive or negative (Logistic Regression and DistilBERT) and ranks areas to improve.

**Data:** `feedback.csv` is synthetic (300 comments), not real intern feedback.

## Run

    pip install -r requirements.txt
    python intern_sentiment.py feedback.csv --transformer
