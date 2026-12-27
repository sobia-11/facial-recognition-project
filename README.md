
# facial-recognition-project

This is my semester project for facial recognition. I used PyTorch, FastAPI, HTML, CSS and JavaScript.

I made my own CNN model and trained it on the LFW dataset. I did not use any pretrained face recognition model. OpenCV is used for face detection and cropping.

## Dataset Details

- Dataset: LFW
- Total people: 5749
- Total images: 13233
- Maximum images per person: 530
- Minimum images per person: 1
- People with one image: 4069
- People with multiple images: 1680
- Image size: 250 x 250
- Image mode: RGB

## Dataset Splitting

I selected people with at least two images and divided them into three sets.

| Dataset | People | Percentage |
|---|---:|---:|
| Training | 1176 | 70% |
| Validation | 252 | 15% |
| Testing | 252 | 15% |
| Total | 1680 | 100% |

No person is present in more than one set.

## Model Details

| Parameter | Value |
|---|---|
| Model | Custom Siamese CNN |
| Framework | PyTorch |
| Image size | 112 x 112 |
| Embedding size | 128 |
| Normalization | L2 |
| Loss function | Triplet Loss |
| Margin | 0.2 |
| Learning rate | 0.001 |
| Mining method | Semi-hard |
| Total epochs | 15 |
| Best epoch | 12 |

This project uses Contrastive Learning with Triplet Loss. New people can be added without training the model again.

## Mining Results

I trained three mining methods for 5 epochs each.

| Mining Method | Training Loss | Validation Loss | Validation Accuracy |
|---|---:|---:|---:|
| Easy | 0.0000 | 0.1474 | 71.43% |
| Semi-hard | 0.1481 | 0.1129 | 76.98% |
| Hard | 0.2025 | 0.1969 | 79.76% |

I selected semi-hard mining because it had the lowest validation loss.

## Final Results

| Metric | Value |
|---|---:|
| Validation loss | 0.0835 |
| Test loss | 0.0919 |
| Validation triplet accuracy | 82.14% |
| Test triplet accuracy | 81.35% |
| Verification accuracy | 97.02% |
| ROC AUC | 0.8288 |
| Precision | 0.7949 |
| Recall | 0.0312 |
| F1 score | 0.0600 |
| Saved verification threshold | 0.9600 |
| App default threshold | 0.9437 |

Verification accuracy and identification accuracy are different. The verification results are also affected by class imbalance.

## Project Folders

- `backend/` — Backend files
- `frontend/` — HTML, CSS and JavaScript files
- `models/` — Saved model and config file
- `notebooks/` — Training notebook
- `results/` — Results and graphs
- `src/` — Testing scripts
- `gallery/` — Local gallery folder
- `outputs/` — Output folder
- `requirements.txt` — Required libraries
- `.gitignore` — Files that should not be uploaded

## Training

I trained my model on Kaggle using GPU. The notebook inside the `notebooks` folder contains all training and evaluation work.

## How to Run

Run these commands in Windows CMD from the project folder.

```cmd
python -m venv %USERPROFILE%\ann-face-env
"%USERPROFILE%\ann-face-env\Scripts\python.exe" -m pip install -r requirements.txt
"%USERPROFILE%\ann-face-env\Scripts\python.exe" -m src.test_model
"%USERPROFILE%\ann-face-env\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in the browser.

## Testing

The testing scripts are present in the `src` folder.

- `test_model.py`
- `smoke.py`
- `pair_report.py`

The results and graphs are saved in the `results` folder.

The system stores average embeddings in JSON. Cosine similarity is used for identification. If the similarity is below the threshold, the person is marked as Unknown.

## Demo Dataset

I prepared a small demo dataset using public Georgia Tech images.

- Enrolled people: 5
- Enrollment images: 50
- Test images: 35

Dataset images and private gallery data should not be uploaded to the repository.

## Daily Progress

### Day 1 - 16 December 2026

- Created the project folders.
- Added the LFW dataset on Kaggle.
- Checked the dataset structure.
- Counted the total people and images.

### Day 2 - 17 December 2026

- Checked people with one and multiple images.
- Checked class imbalance.
- Split the dataset into training, validation and testing sets.
- Resized and normalized the images.

### Day 3 - 18 December 2026

- Uploaded the Jupyter notebook to GitHub.
- Added data exploration and image preprocessing work.

### Day 4 - 19 December 2026

- Created my own Siamese CNN model.
- Added the 128-dimensional embedding layer.
- Applied L2 normalization.
- Implemented Triplet Loss.

### Day 6 - 21 December 2026

- Trained easy, semi-hard and hard mining methods.
- Compared training loss, validation loss and accuracy.
- Made comparison graphs.
- Selected semi-hard mining for final training.

### Day 7 - 22 December 2026

- Trained the final model for 15 epochs.
- Selected the best model at epoch 12.
- Saved the model weights and config file.
- Saved the results and graphs.

### Days 9–11 - 24 to 26 December 2026

- Worked on the backend and frontend.
- Connected the backend with the frontend.
- Added testing scripts.
- Tested image and video recognition on my laptop.
- Organized the project files.

### Day 12 - 27 December 2026

- Checked the project requirements.
- Reviewed the notebook and saved results.
- Checked the model and project files.
- Corrected the README and updated the results.
