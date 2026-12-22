# 🌾 Crop Yield Prediction

A Streamlit app that predicts crop yield from field conditions and suggests how to improve it.

## Features

- Predicts the yield for every row of an uploaded CSV file
- Compares predictions with recorded yields
- Writes recommendations for a chosen field with an AI model

## How it works

A linear regression is trained on 4,000 field records with soil quality, seed variety, fertilizer, sunny days, rainfall and irrigation. For recommendations, the field data and the predicted yield are sent to a language model on Groq.

In 5-fold cross-validation the model reaches an R² of **0.935** with a mean error of **40.6 kg/ha** (run `python model.py` to repeat it).

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aamirk4560/crop-yield-prediction.git
cd crop-yield-prediction
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # then add your API key to .env
streamlit run app.py
```

The app opens at http://localhost:8501.

## API key

The key is read from an environment variable and is never stored in the code.

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Create one at https://console.groq.com/keys |
| `GROQ_MODEL` | No | Another [Groq model](https://console.groq.com/docs/models). The default is `openai/gpt-oss-20b` |

- **On your computer:** put the key in `.env`. Git ignores this file, so it is not uploaded.
- **On Hugging Face Spaces:** open the Space's **Settings**, then **Variables and secrets**, and add a **secret** named `GROQ_API_KEY`.
- **On Streamlit Community Cloud:** open the app's **Settings**, then **Secrets**, and add `GROQ_API_KEY = "your-key"`.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `model.py` | Data checks, training and evaluation |
| `llm.py` | Groq API wrapper |
| `data/agricultural_yield.csv` | Sample and training data |
| `test_app.py`, `test_llm.py` | Tests |
| `.env.example` | Template for the API key |

## Tests

```bash
pip install pytest
python -m pytest
```

The tests need no API key and make no paid requests.

## Limitations

- The records follow an almost perfect linear pattern, which suggests simulated data. Do not expect the same accuracy on real fields.

## Author

Aamir Ali ([@Aamirk4560](https://github.com/Aamirk4560))
