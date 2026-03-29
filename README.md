<<<<<<< HEAD
# Cancer Detection using CNN

Deep Learning system to classify medical images as Cancerous or Non-Cancerous.

## Features
- **CNN Models**: Custom CNN and MobileNetV2 Transfer Learning.
- **Data Augmentation**: Robust training pipeline.
- **Real-Time Inference**: FastAPI backend + HTML frontend.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Prepare Data:
   Place images in `data/train/cancer`, `data/train/no_cancer`, etc.

3. Train Model:
   ```bash
   python src/train.py
   ```

4. Run API:
   ```bash
   uvicorn src.app:app --reload
   ```

5. Use UI:
   Open `ui/index.html` in your browser.
=======
# Cancer-Detection
ml project
>>>>>>> ea290bafa78e708779ff0fc42102c716376856e3
