import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys
import random
from sklearn.model_selection import train_test_split

# Suppress tensorflow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
    from tensorflow.keras.applications import EfficientNetB0
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.utils import to_categorical
except ImportError:
    print("TensorFlow is not installed. Please run: pip install -r requirements.txt")
    sys.exit(1)

# --- Calorie Mapping for Food-101 Classes (Approximate calories per 100g) ---
# Note: These are general estimates for educational purposes.
CALORIE_DATA = {
    'apple_pie': 237, 'baby_back_ribs': 292, 'baklava': 434, 'beef_carpaccio': 130, 'beef_tartare': 150,
    'beet_salad': 43, 'beignets': 400, 'bibimbap': 150, 'bread_pudding': 153, 'breakfast_burrito': 200,
    'bruschetta': 200, 'caesar_salad': 44, 'cannoli': 250, 'caprese_salad': 80, 'carrot_cake': 415,
    'ceviche': 80, 'cheese_plate': 350, 'cheesecake': 321, 'chicken_curry': 150, 'chicken_quesadilla': 220,
    'chicken_wings': 203, 'chocolate_cake': 371, 'chocolate_mousse': 225, 'churros': 447, 'clam_chowder': 86,
    'club_sandwich': 220, 'crab_cakes': 200, 'creme_brulee': 300, 'croque_madame': 300, 'cup_cakes': 300,
    'deviled_eggs': 150, 'donuts': 452, 'dumplings': 120, 'edamame': 122, 'eggs_benedict': 250,
    'escargots': 100, 'falafel': 333, 'filet_mignon': 267, 'fish_and_chips': 232, 'foie_gras': 462,
    'french_fries': 312, 'french_onion_soup': 50, 'french_toast': 229, 'fried_calamari': 175, 'fried_rice': 174,
    'frozen_yogurt': 159, 'garlic_bread': 350, 'gnocchi': 170, 'greek_salad': 100, 'grilled_cheese_sandwich': 300,
    'grilled_salmon': 200, 'guacamole': 157, 'gyoza': 150, 'hamburger': 295, 'hot_and_sour_soup': 40,
    'hot_dog': 290, 'hummus': 166, 'ice_cream': 207, 'lasagna': 135, 'lobster_bisque': 100,
    'lobster_roll_sandwich': 250, 'macaroni_and_cheese': 164, 'macarons': 400, 'miso_soup': 40, 'mussels': 172,
    'nachos': 300, 'omelette': 154, 'onion_rings': 400, 'oysters': 81, 'pad_thai': 150,
    'paella': 150, 'pancakes': 227, 'panna_cotta': 300, 'peking_duck': 300, 'pho': 45,
    'pizza': 266, 'pork_chop': 250, 'poutine': 150, 'prime_rib': 300, 'pulled_pork_sandwich': 250,
    'ramen': 436, 'ravioli': 200, 'red_velvet_cake': 350, 'risotto': 150, 'samosa': 262,
    'sashimi': 150, 'scallops': 111, 'seaweed_salad': 50, 'shrimp_and_grits': 250, 'spaghetti_bolognese': 150,
    'spaghetti_carbonara': 200, 'spring_rolls': 250, 'steak': 271, 'strawberry_shortcake': 300, 'sushi': 150,
    'tacos': 226, 'takoyaki': 200, 'tiramisu': 300, 'tuna_tartare': 150, 'waffles': 291, 'miso_soup': 40 # duplicate removed in logic
}

def load_data(data_dir, num_images_per_class=100, img_size=(224, 224)):
    """
    Loads images from the Food-101 dataset.
    Expects labels to be folder names.
    """
    images = []
    labels = []
    
    if not os.path.exists(data_dir):
        print("="*60)
        print(f"❌ Error: Dataset Directory '{data_dir}' not found.")
        print("="*60)
        print("Please follow these steps:")
        print("1. Go to: https://www.kaggle.com/dansbecker/food-101")
        print("2. Download the 'food-101.zip' and extract it.")
        print("3. Move the 'images' folder into this TASK 5 directory.")
        print("="*60)
        sys.exit(1)

    class_names = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    class_map = {name: i for i, name in enumerate(class_names)}
    
    print(f"Found {len(class_names)} food classes.")
    
    for class_name in class_names:
        class_path = os.path.join(data_dir, class_name)
        file_list = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        sample_size = min(num_images_per_class, len(file_list))
        sampled_files = random.sample(file_list, sample_size)
        
        for filename in sampled_files:
            img_path = os.path.join(class_path, filename)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, img_size)
                images.append(img)
                labels.append(class_map[class_name])
                
    return np.array(images, dtype='float32') / 255.0, np.array(labels), class_names

def build_food_model(input_shape, num_classes):
    """
    Uses EfficientNetB0 for high-accuracy food recognition.
    """
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model

def main():
    data_dir = "images" # Assuming user puts Food-101 images here
    img_size = (224, 224) # EfficientNetB0 standard size
    
    # 1. Load Data
    print("\n--- Loading Food-101 Data ---")
    # Using 50 images per class for a quick demo; increase for full training
    X, y, class_names = load_data(data_dir, num_images_per_class=50, img_size=img_size)
    y_cat = to_categorical(y, num_classes=len(class_names))
    
    # 2. Split
    X_train, X_test, y_train_cat, y_test_cat = train_test_split(X, y_cat, test_size=0.2, random_state=42)
    _, _, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Build & Train
    print("\n--- Building Deep Food Recognition Model (EfficientNetB0) ---")
    model = build_food_model(input_shape=(img_size[0], img_size[1], 3), num_classes=len(class_names))
    
    print("\n--- Training Model ---")
    # Training for a few epochs as a baseline
    history = model.fit(X_train, y_train_cat, epochs=5, validation_data=(X_test, y_test_cat), batch_size=32)
    
    print("✅ Training complete!")
    
    # 4. Predict and Estimate Calories
    print("\n--- Generating Predictions and Calorie Estimates ---")
    predictions = model.predict(X_test)
    y_pred = np.argmax(predictions, axis=1)
    
    plt.figure(figsize=(15, 10))
    for i in range(12):
        idx = random.randint(0, len(X_test) - 1)
        img = X_test[idx]
        true_class = class_names[y_test[idx]]
        pred_class = class_names[y_pred[idx]]
        
        # Get calorie estimate
        calories = CALORIE_DATA.get(pred_class, "Unknown")
        
        plt.subplot(3, 4, i + 1)
        plt.imshow(img)
        title = f"True: {true_class}\nPred: {pred_class}\nEst. Cals: {calories} kcal/100g"
        color = 'green' if true_class == pred_class else 'red'
        plt.title(title, color=color, fontsize=9)
        plt.axis('off')
        
    plt.tight_layout()
    plt.savefig('food_recognition_results.png')
    print("💾 Saved results visualization as 'food_recognition_results.png'")
    
    print("\nModel execution finished. Check the generated plot for calorie insights!")

if __name__ == "__main__":
    main()
