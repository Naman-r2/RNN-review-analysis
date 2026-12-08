# RNN-review-analysis

Sentiment analysis of movie reviews with a simple recurrent neural network trained on the IMDB dataset. A Streamlit app takes a review as text and labels it positive or negative, with the model's score.

## How it works

**Data.** The IMDB review dataset that ships with Keras (`tensorflow.keras.datasets.imdb`): 25,000 training and 25,000 test reviews, already encoded as word indices and labelled 0 (negative) or 1 (positive). The vocabulary is limited to the 10,000 most frequent words. Nothing is stored in this repository; Keras downloads the data and the word index on first use.

**Preprocessing.** Every review is padded or truncated to 500 tokens.

**Model** (`simplernn.ipynb`):

| Layer | Details |
| --- | --- |
| Embedding | 10,000 words to 128 dimensions |
| SimpleRNN | 128 units |
| Dense | 1 unit, sigmoid |

About 1.3 million parameters. It is trained with Adam and binary cross-entropy, batch size 64, up to 10 epochs, with 20% of the training data held out for validation and early stopping on validation loss (patience 5).

**Result.** In the run saved in `simplernn.ipynb`, `model.evaluate` on the 25,000 test reviews gives an accuracy of 0.80.

**Prediction.** `main.py` lower-cases the review, splits it on whitespace, maps each word to its IMDB index, pads to 500 tokens and runs the model. A score above 0.5 is reported as positive.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Streamlit app |
| `simplernn.ipynb` | Loads IMDB, builds and trains the SimpleRNN, saves the model |
| `prediction.ipynb` | Loads the saved model and classifies an example review |
| `embedding.ipynb` | Stand-alone walkthrough of one-hot encoding, padding and the Keras `Embedding` layer on a few toy sentences |
| `simplernn_imdb_model.h5` | Trained model loaded by `main.py` and `prediction.ipynb` |
| `requirements.txt` | Python dependencies |

## Running it

```bash
git clone https://github.com/Naman-r2/RNN-review-analysis.git
cd RNN-review-analysis

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run main.py
```

Paste a review and press **Classify**. The first start needs an internet connection so Keras can download the IMDB word index. Run the command from the repository root, because the app opens `simplernn_imdb_model.h5` by relative path.

To retrain, run `simplernn.ipynb` from top to bottom. It overwrites `simplernn_imdb_model.h5`.

## Notes

- The `SimpleRNN` layer in the notebook uses `tanh`, while the configuration stored in the committed `simplernn_imdb_model.h5` uses ReLU and was written by an older Keras version. The committed model file therefore does not come from the notebook run whose outputs are saved here, and the 0.80 test accuracy applies to that notebook run.
- If loading the model fails on a recent TensorFlow release with an error about an unrecognised `time_major` argument, re-run `simplernn.ipynb` to produce a model file in the format your installed version expects.
- The app's text handling is basic. Punctuation is not stripped, so "great!" is treated as an unknown word, and the app does not cap word indices at the 10,000-word vocabulary the model was trained with, so reviews containing rarer words can fail or give unreliable scores.
- A SimpleRNN struggles with long reviews. An LSTM or GRU would be the usual next step.
- `requirements.txt` does not pin versions.
