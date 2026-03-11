import os
import cv2
import numpy as np

def generate_mock_food_data(base_dir="images", num_classes=5, imgs_per_class=10):
    food_types = [
        'apple_pie', 'pizza', 'hamburger', ' Caesar_salad', 'chocolate_cake'
    ]
    
    os.makedirs(base_dir, exist_ok=True)
    
    for food in food_types[:num_classes]:
        class_dir = os.path.join(base_dir, food)
        os.makedirs(class_dir, exist_ok=True)
        
        for i in range(imgs_per_class):
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            
            # Simple color patterns for mock recognition
            if food == 'apple_pie':
                color = (139, 69, 19) # Brownish
                cv2.circle(img, (112, 112), 80, color, -1)
            elif food == 'pizza':
                color = (0, 165, 255) # Orange-ish
                cv2.circle(img, (112, 112), 90, color, -1)
                cv2.circle(img, (80, 80), 10, (0, 0, 255), -1) # Pepperoni
            elif food == 'hamburger':
                color = (42, 42, 165) # Dark brown bun
                cv2.rectangle(img, (50, 80), (170, 140), color, -1)
            elif food == ' Caesar_salad':
                color = (0, 255, 0) # Green lettuce
                cv2.fillPoly(img, [np.array([[112,50], [50,150], [170,150]])], color)
            elif food == 'chocolate_cake':
                color = (19, 39, 69) # Dark chocolate
                cv2.rectangle(img, (60, 60), (160, 160), color, -1)
            
            # Add noise
            noise = np.random.randint(0, 30, (224, 224, 3), dtype=np.uint8)
            img = cv2.add(img, noise)
            
            cv2.imwrite(os.path.join(class_dir, f"mock_{i}.jpg"), img)
            
    print(f"✅ Generated mock food dataset in {base_dir}/")

if __name__ == "__main__":
    generate_mock_food_data()
