# Animal Classifier: EfficientNet-B2 with unknown detection

An image classifier for 10 animals that gives one of three answers:

```
Known class: Dog (94% confidence).
Unknown class: Unfamiliar object.
Uncertain prediction: Needs human review.
```

Classes: butterfly, cat, chicken, cow, dog, elephant, horse, sheep, spider, squirrel.

## Dataset
[Animals-10 (Kaggle)](https://www.kaggle.com/datasets/alessiocorrado99/animals10): 26,196 images.
The Italian folder names were renamed to English.
The data was split 70 / 15 / 15 with `split-folders` (seed 42): 18,334 train, 3,925 validation and 3,937 test images.

## Model (`Assignment_Efficient.ipynb`)
- **Backbone:** EfficientNet-B2, pretrained on ImageNet and frozen; input 260×260.
- **Head:** GlobalAveragePooling → BatchNorm → Dropout 0.4 → Dense 256 (ReLU) → Dropout 0.3 → Dense 10 (softmax).
- **Data augmentation:** horizontal flip, rotation ±15%, zoom 15%, contrast 15%.
- **Training:** Adam (learning rate 1e-3), up to 15 epochs.
  `EarlyStopping` (patience 4, best weights restored), `ReduceLROnPlateau` (factor 0.2) and `ModelCheckpoint`.

## Results (test set, 3,937 images)
| Metric | Score |
|---|---|
| Accuracy | 98.30% |
| Precision (weighted) | 98.30% |
| Recall (weighted) | 98.30% |
| F1-score (weighted) | 98.30% |

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| butterfly | 98.74 | 98.74 | 98.74 | 318 |
| cat | 98.41 | 98.80 | 98.61 | 251 |
| chicken | 99.78 | 98.93 | 99.35 | 466 |
| cow | 96.68 | 93.24 | 94.93 | 281 |
| dog | 98.11 | 99.32 | 98.71 | 732 |
| elephant | 99.54 | 98.62 | 99.08 | 218 |
| horse | 97.72 | 97.72 | 97.72 | 394 |
| sheep | 93.53 | 95.24 | 94.37 | 273 |
| spider | 99.31 | 99.59 | 99.45 | 724 |
| squirrel | 99.28 | 98.93 | 99.11 | 280 |

Cow and sheep are the hardest classes; they are most often confused with each other.

## How the three answers are chosen
1. **Unknown:** the photo is far from all training photos in the model's feature space (needs `novelty.npz`, see below),
   or the top confidence is below 50%.
2. **Known:** the top confidence is at least 80%.
3. **Uncertain, needs human review:** anything in between.

Why the extra check: a softmax classifier always spreads 100% over its 10 classes, so it can be very confident about things it has never seen.
In testing, a random-noise image came out as "Butterfly 98%" on confidence alone.
With the novelty check, the same image is correctly flagged as unknown.

## Repository layout
```
Assignment_Efficient/
├── Assignment_Efficient.ipynb   training + evaluation notebook (Google Colab)
├── render.yaml                  Render deployment settings
├── backend/                     Python API (FastAPI + TensorFlow Lite)
│   ├── app.py                   /predict, /health, and serves the frontend at /
│   ├── model.tflite             the trained model, converted for the server
│   ├── requirements.txt
│   ├── build_novelty.py         creates novelty.npz (unknown check)
│   ├── convert_to_tflite.py     re-creates model.tflite after retraining
│   ├── animal_classifier.keras  ← upload here (saved by the notebook)
│   ├── class_names.json         ← upload here (saved by the notebook; required)
│   └── novelty.npz              ← upload here after running build_novelty.py
└── frontend/
    └── index.html               upload page (served by the backend, or host on Vercel)
```
`model.tflite` is the same model as `animal_classifier.keras` (outputs match to within 1e-6), so the server doesn't need TensorFlow.

## Create the unknown check (`novelty.npz`) in Colab
Re-run the notebook's split cell (same seed, so it gives the same split). Then run:
```python
%cd /content
!git clone https://github.com/manishkumar-be/Assignment_Efficient.git
%cd Assignment_Efficient/backend
!python build_novelty.py --model animal_classifier.keras \
    --data /content/Animal_Project/train --calib-data /content/Animal_Project/val
from google.colab import files; files.download('novelty.npz')
```
Then upload `novelty.npz` into the `backend/` folder of this repo.

## Run locally
```bash
pip install -r backend/requirements.txt
uvicorn app:app --app-dir backend --reload        # open http://127.0.0.1:8000
```

## Deploy on Render (free)
1. On render.com: **New → Blueprint**, then select this repository. `render.yaml` sets Python 3.12, the free plan and the health check.
2. Open `https://<service>.onrender.com`. `/health` should show `"novelty_check": true` once `novelty.npz` is in the repo.
3. The confidence thresholds can be changed in Render's environment settings (`KNOWN_MIN_CONFIDENCE`, `UNKNOWN_BELOW`).

The free plan sleeps after 15 idle minutes, so the first request afterwards takes about a minute.

## Optional: frontend on Vercel
The backend already serves the page. To also host the page on Vercel, set `BACKEND_URL` in `frontend/index.html`
to your Render URL, then on vercel.com choose **Add New → Project**, select this repo,
set Root Directory to `frontend` and Framework to *Other*, and deploy.
