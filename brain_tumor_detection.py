import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from warnings import filterwarnings

filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_DATA  = "C:\\Users\\HP\\.cache\\kagglehub\\datasets\\masoudnickparvar\\brain-tumor-mri-dataset\\versions\\1\\Training"
TEST_DATA   = "C:\\Users\\HP\\.cache\\kagglehub\\datasets\\masoudnickparvar\\brain-tumor-mri-dataset\\versions\\1\\Testing"
IMG_SIZE    = (150, 150)
BATCH_SIZE  = 32
EPOCHS      = 10
LEARN_RATE  = 0.001

# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    """Load and prepare training, validation, and test data generators."""

    print("=" * 50)
    print("  Loading Dataset")
    print("=" * 50)
    print("Training directories:", os.listdir(TRAIN_DATA))
    print("Testing directories :", os.listdir(TEST_DATA))

    # training generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale           = 1./255,
        validation_split  = 0.2,
        rotation_range    = 15,
        width_shift_range = 0.1,
        height_shift_range= 0.1,
        shear_range       = 0.1,
        zoom_range        = 0.1,
        horizontal_flip   = True,
        fill_mode         = 'nearest'
    )

    # validation generator (no augmentation)
    val_datagen  = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    # test generator (no augmentation)
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DATA,
        target_size = IMG_SIZE,
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        subset      = 'training',
        shuffle     = True
    )

    val_generator = val_datagen.flow_from_directory(
        TRAIN_DATA,
        target_size = IMG_SIZE,
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        subset      = 'validation',
        shuffle     = False
    )

    test_generator = test_datagen.flow_from_directory(
        TEST_DATA,
        target_size = IMG_SIZE,
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        shuffle     = False
    )

    print("\nClasses          :", train_generator.class_indices)
    print("Number of classes:", train_generator.num_classes)
    print("Training samples :", train_generator.samples)
    print("Validation samples:", val_generator.samples)
    print("Test samples     :", test_generator.samples)

    return train_generator, val_generator, test_generator


# ============================================================
# MODEL
# ============================================================

def build_model(num_classes):
    """Build and compile the CNN model."""

    model = Sequential([
        # --- Block 1: 32 filters ---
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(150, 150, 3)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # --- Block 2: 64 filters ---
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # --- Block 3: 128 filters ---
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # --- Block 4: 256 filters ---
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.5),

        # --- Fully Connected Layers ---
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer = Adam(learning_rate=LEARN_RATE),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )

    return model


# ============================================================
# CALLBACKS
# ============================================================

def get_callbacks():
    """Define training callbacks."""

    early_stopping = EarlyStopping(
        monitor             = 'val_accuracy',
        patience            = 5,
        restore_best_weights= True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor  = 'val_loss',
        factor   = 0.2,
        patience = 3,
        min_lr   = 0.0001
    )

    return [early_stopping, reduce_lr]


# ============================================================
# PLOTTING
# ============================================================

def plot_history(history):
    """Plot training and validation accuracy and loss curves."""

    plt.figure(figsize=(12, 4))

    # accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'],     label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'],     label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================

def main():
    # load data
    train_generator, val_generator, test_generator = load_data()

    # build model
    print("\n" + "=" * 50)
    print("  Model Architecture")
    print("=" * 50)
    model = build_model(train_generator.num_classes)
    model.summary()

    # train model
    print("\n" + "=" * 50)
    print("  Training")
    print("=" * 50)
    history = model.fit(
        train_generator,
        validation_data = val_generator,
        epochs          = EPOCHS,
        callbacks       = get_callbacks(),
        verbose         = 1
    )

    # evaluate model
    print("\n" + "=" * 50)
    print("  Evaluation")
    print("=" * 50)
    test_loss, test_accuracy = model.evaluate(test_generator, verbose=0)
    print(f"  Test Accuracy : {test_accuracy:.4f}")
    print(f"  Test Loss     : {test_loss:.4f}")

    # plot results
    plot_history(history)

    # save model (uncomment to save)
    # model.save('brain_tumor_detection_cnn_model.h5')
    # print("Model saved successfully!")


if __name__ == "__main__":
    main()
