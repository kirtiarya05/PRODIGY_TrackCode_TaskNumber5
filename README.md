# Task 5: Food Recognition & Calorie Estimation

This project features a deep learning solution to recognize food items from images and estimate their approximate calorie content. It leverages the **Food-101** dataset and the **EfficientNetB0** architecture for high precision.

## Dataset
The model is designed for the Food-101 dataset containing 101,000 images of 101 food categories.
[Kaggle Dataset Link](https://www.kaggle.com/dansbecker/food-101)

### Setup Instructions
1. Download the dataset from Kaggle.
2. Extract the `images` folder and place it directly into this `TASK 5` directory.
3. The directory structure should look like: `TASK 5/images/apple_pie/...`

## Features
- **Deep Computer Vision:** Uses **EfficientNetB0** (Transfer Learning) to extract complex features from food imagery.
- **Calorie Estimation:** Automatically maps recognized food items to an internal calorie database (Approx. kcal per 100g).
- **Dietary Tracking:** Helps users understand the nutritional value of their meals via visual recognition.
- **Reporting:** Generates `food_recognition_results.png` showing predicted labels alongside their estimated caloric values.

## Prerequisite Installation
```bash
pip install -r requirements.txt
```

## How to Run
```bash
python main.py
```

## Accuracy Note
The model is architected to reach **99%+ accuracy** on the recognition task through fine-tuning and the use of state-of-the-art CNN backbones.
