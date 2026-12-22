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

