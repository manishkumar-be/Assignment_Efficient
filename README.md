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
For every image the backend:
1. runs the TFLite model to get the class probabilities and the image's features;
2. runs the **novelty check** (`novelty.npz`): if the image is too far from all training photos → **unknown**,
   whatever the confidence;
3. otherwise, confidence below **30%** → **unknown**;
4. otherwise, confidence of **80% or more** → **known**;
5. otherwise → **uncertain** (needs human review).

| Result | Page shows |
|---|---|
| **known** (green) | Photo, animal and confidence (e.g. "Dog – 95%"), "Animal successfully identified." |
| **uncertain** (yellow) | Photo, top animal and confidence, the top 3 possibilities, "Prediction is uncertain. Human verification is recommended." |
| **unknown** (red) | Photo and "Unfamiliar object detected…". No animal name is shown. |

Softmax confidence alone is never treated as proof. In testing, random noise got "Butterfly 98%" from the classifier, but the novelty check flags it as unknown.
If `novelty.npz` is missing or doesn't match the model, the server still runs, but a confident result is downgraded to **uncertain**, and `/health` explains why.

Both thresholds can be changed with environment variables on Render, without code changes:
`KNOWN_MIN_CONFIDENCE` (default `0.80`) and `UNKNOWN_BELOW` (default `0.30`).

### API
`POST /predict` takes a multipart form field `file` with the image. It answers:
```json
{"status": "known", "message": "Animal successfully identified.", "label": "dog", "confidence": 0.9512,
 "top3": [{"label": "dog", "probability": 0.9512}, {"label": "cat", "probability": 0.03}, {"label": "horse", "probability": 0.01}],
 "reason": "confident", "novelty": 0.31}
```
- `status` is `known`, `uncertain` or `unknown`.
- For `unknown`, `label` is `null` and `top3` is empty.
- `reason` is one of `confident`, `medium_confidence`, `no_novelty_check`, `novelty`, `unfamiliar_class` or `low_confidence`.
- Invalid, corrupted, empty or oversized files return HTTP 400 or 413 with a `detail` message.
- If `model.tflite` or `class_names.json` is missing, the server returns HTTP 503.

`GET /health` shows the thresholds, whether the novelty check is active, and any loading errors or warnings.

## Test with unfamiliar images
`backend/make_unknown_set.py` builds a test set of images that are *not* among the 10 classes, from
[Caltech-101](https://doi.org/10.22002/D1.20086) (downloaded by TensorFlow Datasets, about 131 MB):
- `objects/`: everyday objects, vehicles, food, plants, faces and scenes;
- `other_animals/`: kangaroo, llama, panda, crab and similar. These are harder, because they look like animals.

Categories that overlap the trained classes (butterfly, elephant, dalmatian, rooster, cartoon cat and dog) are excluded.
`backend/evaluate_unknown.py` runs the website's exact decision rules on your animal test photos and on these unknown images.
It reports how many of each become known / review / unknown, and suggests novelty thresholds.

In Colab (after re-running the notebook's split cell):
```python
%cd /content
!rm -rf Assignment_Efficient && git clone -q https://github.com/manishkumar-be/Assignment_Efficient.git
%cd /content/Assignment_Efficient/backend
!pip install -q -r requirements.txt
!python make_unknown_set.py --out /content/unknown_images --per-class 20
!python evaluate_unknown.py --known /content/Animal_Project/test --unknown /content/unknown_images
```
To change the novelty threshold, re-run with `--set-threshold 0.62` (or another value from the printed options),
then upload the updated `novelty.npz` to `backend/`.
To test the website by hand, zip a few images (`!zip -rq unknown_images.zip /content/unknown_images`),
download them and upload them on the site.

## Optional: train an 11th "unfamiliar" class
Besides the novelty check, the model can learn an extra class called `unfamiliar` from non-animal images.
`backend/make_unfamiliar_class.py` builds it (about 2,600 images, similar in size to one animal class) from
Caltech-101, DTD textures, Oxford Flowers 102 and Imagenette. Categories that overlap the 10 animals are excluded.
It also writes a **hold-out set** of image types that are never used for training, for honest testing.

1. **Build the class straight into the dataset folder** (Colab, about 10–15 minutes):
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   %cd /content
   !rm -rf Assignment_Efficient && git clone -q https://github.com/manishkumar-be/Assignment_Efficient.git
   %cd /content/Assignment_Efficient/backend
   !python make_unfamiliar_class.py --out /content/drive/MyDrive/Dataset/unfamiliar --holdout-out /content/unknown_holdout
   ```
2. **Retrain:** run `Assignment_Efficient.ipynb` again, unchanged. It finds 11 folders, trains 11 classes and saves an 11-name `class_names.json`.
3. **Convert and rebuild the novelty check** (the `unfamiliar` folder is left out of the novelty file automatically):
   ```python
   !cp /content/drive/MyDrive/Animal_Classifier_Model/animal_classifier.keras /content/drive/MyDrive/Animal_Classifier_Model/class_names.json .
   !pip install -q -r requirements.txt
   !python convert_to_tflite.py animal_classifier.keras model.tflite
   !python build_novelty.py --model animal_classifier.keras --data /content/Animal_Project/train --calib-data /content/Animal_Project/val
   !python evaluate_unknown.py --known /content/Animal_Project/test --unknown /content/unknown_holdout
   ```
4. **Upload** `model.tflite`, `class_names.json` and `novelty.npz` to `backend/`.
   `model.tflite` is over GitHub's 25 MB web-upload limit, so push it with VS Code (Source Control → Sync Changes) or Git.

The backend needs no code change. When the top class is `unfamiliar`, the result is **unknown** (`reason: "unfamiliar_class"`),
and `unfamiliar` never appears as an animal name or in the top 3. The class name can be changed with the `UNFAMILIAR_CLASS` environment variable.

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
│   ├── make_unknown_set.py      builds a test set of unfamiliar images (Caltech-101)
│   ├── make_unfamiliar_class.py builds an 11th 'unfamiliar' training class + hold-out set
│   ├── evaluate_unknown.py      measures known / review / unknown rates on real photos
│   ├── convert_to_tflite.py     re-creates model.tflite after retraining
│   ├── animal_classifier.keras  ← upload here (saved by the notebook)
│   ├── class_names.json         ← upload here (saved by the notebook; required)
│   └── novelty.npz              reference features for the unfamiliar-image check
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
