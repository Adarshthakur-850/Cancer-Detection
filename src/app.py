from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import io
from PIL import Image
import os
from src.config import MODEL_PATH, IMG_HEIGHT, IMG_WIDTH

app = FastAPI(title="Cancer Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None

@app.on_event("startup")
def load_startup_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print("Warning: Model not found at start. Please train the model.")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model not loaded. Please train the model first."}

    # Read image
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert('RGB')
    img = img.resize((IMG_HEIGHT, IMG_WIDTH))
    
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    prediction = model.predict(img_array)
    confidence = float(prediction[0][0])
    
    # 0=Cancer, 1=No Cancer
    if confidence < 0.5:
        label = "Cancer"
        prob = (1 - confidence) * 100
    else:
        label = "No Cancer"
        prob = confidence * 100
        
    return {
        "label": label,
        "confidence": round(prob, 2),
        "raw_score": confidence
    }
