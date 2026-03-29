import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import sys
import os
from src.config import MODEL_PATH, IMG_HEIGHT, IMG_WIDTH

def predict_image(image_path):
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Please train the model first.")
        return

    model = load_model(MODEL_PATH)
    
    img = image.load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    prediction = model.predict(img_array)
    confidence = prediction[0][0]
    
    # Logic: 0=Cancer, 1=No Cancer (based on alphabetical folder order: 'cancer' vs 'no_cancer')
    # If folders are 'cancer' and 'no_cancer'
    # class_indices: {'cancer': 0, 'no_cancer': 1}
    # Prediction close to 0 -> Cancer
    # Prediction close to 1 -> No Cancer
    
    if confidence < 0.5:
        # Close to 0 -> Cancer
        label = "Cancer"
        prob = (1 - confidence) * 100
    else:
        # Close to 1 -> No Cancer
        label = "No Cancer" 
        prob = confidence * 100
        
    print(f"Prediction: {label} ({prob:.2f}%)")
    return label, prob

if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict_image(sys.argv[1])
    else:
        print("Usage: python src/inference.py <path_to_image>")
