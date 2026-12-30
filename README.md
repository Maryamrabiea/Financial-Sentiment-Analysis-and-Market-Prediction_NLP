# Financial Sentiment Analysis and Market Prediction

AIE241 Natural Language Processing, Galala University.

Scores the sentiment of stock tweets (VADER, FinBERT, TF-IDF baseline), finds the companies they mention, and tests whether sentiment helps an LSTM predict prices. Intended for students and analysts exploring market mood. It is not financial advice.

## Files
| File | Purpose |
|---|---|
| `NLP_project_code.ipynb` | **Main notebook**: the whole pipeline and live demo |
| `data_collection.py` | Optional collection from news, Reddit and X |
| `sample_posts.csv` | Five made-up posts for a quick test (not used for results) |
| `requirements.txt` | Python packages |

## Run one example (Google Colab)
1. Open `NLP_project.ipynb` in Colab.
2. Choose Runtime > Change runtime type > T4 GPU.
3. Choose Runtime > Run all.
4. When asked for a file, choose `sample_posts.csv`.
5. At the end, type: `Tesla did not meet delivery expectations`

Expected output: the company found (TSLA), the sentiment from FinBERT (with three probabilities and a score), VADER and TF-IDF, then a price and sentiment chart.

The first run downloads the models and data, so it needs internet. The sample is too small for any conclusion about prediction.

The notebook uses Colab's upload and download functions. `pip install -r requirements.txt` installs the packages elsewhere, but those cells would need changing.

## Full data
1. Download `stock_tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/equinxx/stock-tweets-for-sentiment-analysis-and-prediction) (free account). The file is not stored here.
2. Upload it when section 3 asks. The notebook keeps TSLA, AAPL, AMZN, MSFT and AMD, converts times to New York time and removes duplicate texts.

Model comparison uses [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment). Prices come from Yahoo Finance through `yfinance` (2021-09-01 to 2022-10-07).

## Optional data collection
Set the keys you have as environment variables (`NEWSAPI_KEY`, `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `X_BEARER_TOKEN`), then run:

    python data_collection.py --ticker AAPL --query "AAPL OR Apple stock"


## Models and settings
- Sentiment: `ProsusAI/finbert`, `yiyanghkust/finbert-tone` (batch 32, maximum 512 tokens), VADER (threshold 0.05)
- Baselines: majority class; TF-IDF (1-2 words, min_df 2) with balanced logistic regression
- Entities: regex, company names, spaCy `en_core_web_sm`
- Prediction: LSTM (32 and 16 units, dropout 0.2), 20-day input, 5-day output, 70/15/15 split by date, seed 42

## Team
- Member 1, data collection: Mostafa Saleh
- Member 2, sentiment analysis:Maryam Mohamed Adel
- Member 3, entity recognition and features: Andrew Osama
- Member 4, prediction and visualization: Seif Elsayed 

