import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.config import TRAIN_DIR, TEST_DIR, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE

def get_data_generators():
    # Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2 # Use 20% of training data for validation
    )

    # Only rescaling for testing
    test_datagen = ImageDataGenerator(rescale=1./255)

    try:
        train_generator = train_datagen.flow_from_directory(
            TRAIN_DIR,
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='binary',
            subset='training'
        )

        validation_generator = train_datagen.flow_from_directory(
            TRAIN_DIR,
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='binary',
            subset='validation'
        )
    except FileNotFoundError:
        print("Warning: Training directory not found. Please create data/train/cancer and data/train/no_cancer")
        return None, None, None

    # Optional: If you have a separate test folder
    try:
        test_generator = test_datagen.flow_from_directory(
            TEST_DIR,
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='binary',
            shuffle=False
        )
    except:
        print("Test directory not found or empty. Returning None for test_generator.")
        test_generator = None

    return train_generator, validation_generator, test_generator
