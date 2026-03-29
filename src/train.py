import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os

from src.config import EPOCHS, LEARNING_RATE, MODEL_PATH, MODEL_DIR
from src.data_loader import get_data_generators
from src.model import build_transfer_model, build_custom_cnn

def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.savefig(os.path.join(MODEL_DIR, "training_history.png"))
    print(f"Training history saved to {MODEL_DIR}")

def train():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    print("Loading data...")
    train_gen, val_gen, _ = get_data_generators()

    if train_gen is None or train_gen.samples == 0:
        print("No training data found. Please add images to data/train/cancer and data/train/no_cancer")
        return

    print("Building model...")
    # Using Transfer Learning by default as it's more robust
    model = build_transfer_model()
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, save_best_only=True),
        ReduceLROnPlateau(factor=0.2, patience=3)
    ]

    print("Starting training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    plot_history(history)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
