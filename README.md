# facial-recognition-project
A facial recognition system that recognizes people in images, videos and live webcam using deep learning.

## Day 1 - 16 December 2026

- Created the project folders.
- Added the LFW dataset on Kaggle.
- Checked the dataset structure.
- Counted the total number of people and images.
  
### Dataset Details

- Total people: 5749
- Total images: 13233
- Maximum images per person: 530
- Minimum images per person: 1

## Day 2 - 17 December 2026

- Checked the number of people with single and multiple images.
- Explored the class imbalance using a bar graph.
- Displayed the top 10 people with the most images.
- Checked the size and color mode of a sample image.

### Observations

- Total people with one image: 4069
- Total people with multiple images: 1680
- Sample image size: 250 x 250
- Image mode: RGB

### Dataset Splitting

- Selected people with at least two images.
- Split the dataset into training, validation and testing sets.
- Checked that no person appeared in more than one set.

| Dataset | People | Percentage |
|---------|--------|------------|
| Training | 1176 | 70% |
| Validation | 252 | 15% |
| Testing | 252 | 15% |
| Total | 1680 | 100% |

### Image Preprocessing

- Resized images to 112 x 112.
- Converted images into tensors.
- Normalized pixel values between -1 and 1.
- Compared original and preprocessed images.

## Day 3 - 18 December 2026

- Uploaded the Jupyter notebook to GitHub.
- Included dataset exploration, splitting and image preprocessing.

## Day 4 - 19 December 2026

- Created a Siamese network using PyTorch.
- Used CNN layers to extract facial features.
- Added a 128-dimensional embedding layer.
- Applied L2 normalization to the embeddings.
- Implemented triplet loss with a margin of 0.2.

## Day 6 - 21 December 2026

- Implemented training and validation functions.
- Trained easy, semi-hard and hard mining methods for 5 epochs each.
- Compared training loss, validation loss and accuracy.
- Plotted loss and accuracy comparison graphs.
- Retained the trained weights of all three models.

### Training Results

| Mining Method | Training Loss | Validation Loss | Validation Triplet Accuracy |
|---------------|---------------|-----------------|---------------------|
| Easy | 0.0000 | 0.1474 | 71.43% |
| Semi-hard | 0.1487 | 0.1004 | 79.37% |
| Hard | 0.2024 | 0.1970 | 77.78% |

- Semi-hard mining achieved the lowest validation loss and highest validation triplet accuracy.
- Selected semi-hard mining for further training.

## Day 7 - 22 December 2026
- Completed final model training using semi-hard mining for 15 epochs.
- Selected the best model checkpoint at epoch 13.
- Generated training and validation graphs.
- Saved and reloaded model weights successfully.
- Achieved 82.14% validation and 81.35% test triplet accuracy.
- Saved model configuration and evaluation results.


# facial-recognition-project

A simple facial recognition system made with PyTorch, FastAPI, HTML, CSS, and JavaScript. It can enroll new people without retraining, recognize faces in images and videos, and mark unknown faces as **Unknown**.

> No pretrained face recognition models are used. The CNN model is trained from scratch on LFW. OpenCV is only used to detect and crop faces.

## Final Model Results

- Model: Custom Siamese CNN (`128`-number embedding)
- Loss: Triplet Loss (`margin = 0.2`)
- Mining Method: **Semi-hard**
- Epochs: `15` (best saved at **epoch 12**)
- Validation Triplet Accuracy: **82.14%**
- Test Triplet Accuracy: **81.35%**
- Verification ROC AUC: **0.8288**
- Saved Threshold (`threshold.json`): `0.9600` (app default: `0.9437`)

## Project Folders

- `backend/` — FastAPI server, model loader, and face detector
- `frontend/` — Simple HTML, CSS, and JavaScript web page
- `models/` — Saved model (`siamese_model.pth`) and `config.json`
- `notebooks/` — Kaggle notebook used for training and testing
- `results/` — Result CSV files, `threshold.json`, and graphs
- `src/` — Testing scripts (`test_model.py`, `smoke.py`, `pair_report.py`)
- `gallery/` — Local gallery folder (`gallery.json` is ignored by Git)
- `outputs/` — Saved video outputs (ignored by Git)

## How to Run (Windows CMD)

```cmd
python -m venv %USERPROFILE%\ann-face-env
"%USERPROFILE%\ann-face-env\Scripts\python.exe" -m pip install -r requirements.txt
"%USERPROFILE%\ann-face-env\Scripts\python.exe" -m src.test_model
"%USERPROFILE%\ann-face-env\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

## Demo Test (Public Georgia Tech `gt_db`)

I tested a 5-person demo gallery (`10` enroll photos and `5` test photos per person) with the V1 model at threshold `0.9437`:

- Known test photos: **25 / 25** matched correctly
- Full unknown test (`675` photos from 45 other people): `102` skipped by the upright detector; out of `573` detected photos, **522 / 573 (91.1%)** were rejected as Unknown and **51 / 573 (8.9%)** matched wrongly.
- At threshold `0.9600`, wrong matches drop to **26 / 573 (4.5%)** while **24 / 25** known photos still match.

## Daily Progress

### Day 1 - 16 December 2026
- Created the project folders and added the LFW dataset on Kaggle.
- Dataset: **5,749** people, **13,233** images (`1` to `530` images per person).

### Day 2 - 17 December 2026
- Checked single-image (`4,069`) and multi-image (`1,680`) people (`250 x 250` RGB).
- Split multi-image people with no overlap: **1,176** train (`70%`), **252** val (`15%`), **252** test (`15%`).
- Resized images to `112 x 112` and normalized pixels to `[-1, 1]`.

### Day 3 - 18 December 2026
- Uploaded the dataset exploration and preprocessing notebook to GitHub.

### Day 4 - 19 December 2026
- Built the custom Siamese CNN (`128`-D L2-normalized embedding) and Triplet Loss (`margin = 0.2`).

### Day 6 - 21 December 2026
- Trained Easy, Semi-hard, and Hard mining for `5` epochs each:

| Mining Method | Train Loss | Val Loss | Val Triplet Accuracy |
|---|---:|---:|---:|
| Easy | `0.0000` | `0.1474` | `71.43%` |
| **Semi-hard** | `0.1487` | **`0.1004`** | **`79.37%`** |
| Hard | `0.2024` | `0.1970` | `77.78%` |

- Selected **semi-hard** mining for final training.

### Day 7 - 22 December 2026
- Trained the final model for `15` epochs and saved the best checkpoint at **epoch 12**.
- Got **82.14%** validation and **81.35%** test triplet accuracy (`ROC AUC = 0.8288`).
- Saved model weights, config, CSV results, and graphs.

### Days 8–10:  24–26 December 2026
- Connected the FastAPI backend (`backend/`) with the HTML/CSS/JS frontend (`frontend/`).
- Added testing scripts (`src/test_model.py`, `src/smoke.py`, `src/pair_report.py`).
- Improved face detection with eye-pair verification and tested enrollment, image, and video recognition.
