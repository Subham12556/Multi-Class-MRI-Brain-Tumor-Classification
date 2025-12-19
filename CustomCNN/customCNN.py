import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import numpy as np

print("TensorFlow version:", tf.__version__)

# Dataset paths
train_dir = '/kaggle/input/brain-tumor-png/brain_tumor_png/train'
val_dir = '/kaggle/input/brain-tumor-png/brain_tumor_png/val'

# Hyperparameters
IMG_SIZE = 224          # Image size for input
BATCH_SIZE = 32         # Number of images per batch
EPOCHS = 50             # Maximum number of training epochs
DROPOUT_RATE = 0.3      # Dropout rate for regularization
LEARNING_RATE = 0.001   # Initial learning rate

print(f"Image Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Batch Size: {BATCH_SIZE}")
print(f"Dropout Rate: {DROPOUT_RATE}")

# Data augmentation for training set
train_datagen = ImageDataGenerator(
    rescale=1./255,              # Normalize pixel values to [0,1]
    rotation_range=20,           # Randomly rotate images by 20 degrees
    width_shift_range=0.2,       # Randomly shift images horizontally
    height_shift_range=0.2,      # Randomly shift images vertically
    shear_range=0.2,             # Shear transformation
    zoom_range=0.2,              # Random zoom
    horizontal_flip=True,        # Randomly flip images horizontally
    fill_mode='nearest'          # Fill strategy for new pixels
)

# Only rescaling for validation set (no augmentation)
val_datagen = ImageDataGenerator(rescale=1./255)

print("Data generators created successfully!")

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',    # For multi-class classification
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Get number of classes and class names
num_classes = len(train_generator.class_indices)
class_names = list(train_generator.class_indices.keys())

print(f"\nNumber of classes: {num_classes}")
print(f"Class names: {class_names}")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

def build_custom_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), 
                     num_classes=num_classes, 
                     dropout_rate=DROPOUT_RATE):
    """
    Custom CNN architecture with 5 convolutional blocks
    Each block contains: Conv2D -> BatchNorm -> Conv2D -> BatchNorm -> MaxPool -> Dropout
    """
    
    model = models.Sequential(name='Brain_Tumor_CNN')
    
    # =========================================================================
    # BLOCK 1: 32 filters
    # =========================================================================
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                            input_shape=input_shape, name='conv1_1'))
    model.add(layers.BatchNormalization(name='bn1_1'))
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1_2'))
    model.add(layers.BatchNormalization(name='bn1_2'))
    model.add(layers.MaxPooling2D((2, 2), name='pool1'))
    model.add(layers.Dropout(dropout_rate, name='dropout1'))
    
    # =========================================================================
    # BLOCK 2: 64 filters
    # =========================================================================
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2_1'))
    model.add(layers.BatchNormalization(name='bn2_1'))
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2_2'))
    model.add(layers.BatchNormalization(name='bn2_2'))
    model.add(layers.MaxPooling2D((2, 2), name='pool2'))
    model.add(layers.Dropout(dropout_rate, name='dropout2'))
    
    # =========================================================================
    # BLOCK 3: 128 filters
    # =========================================================================
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3_1'))
    model.add(layers.BatchNormalization(name='bn3_1'))
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3_2'))
    model.add(layers.BatchNormalization(name='bn3_2'))
    model.add(layers.MaxPooling2D((2, 2), name='pool3'))
    model.add(layers.Dropout(dropout_rate, name='dropout3'))
    
    # =========================================================================
    # BLOCK 4: 256 filters
    # =========================================================================
    model.add(layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv4_1'))
    model.add(layers.BatchNormalization(name='bn4_1'))
    model.add(layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv4_2'))
    model.add(layers.BatchNormalization(name='bn4_2'))
    model.add(layers.MaxPooling2D((2, 2), name='pool4'))
    model.add(layers.Dropout(dropout_rate, name='dropout4'))
    
    # =========================================================================
    # BLOCK 5: 512 filters
    # =========================================================================
    model.add(layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv5_1'))
    model.add(layers.BatchNormalization(name='bn5_1'))
    model.add(layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv5_2'))
    model.add(layers.BatchNormalization(name='bn5_2'))
    model.add(layers.MaxPooling2D((2, 2), name='pool5'))
    model.add(layers.Dropout(dropout_rate, name='dropout5'))
    
    # =========================================================================
    # FULLY CONNECTED LAYERS
    # =========================================================================
    model.add(layers.Flatten(name='flatten'))
    model.add(layers.Dense(512, activation='relu', name='fc1'))
    model.add(layers.BatchNormalization(name='bn_fc1'))
    model.add(layers.Dropout(dropout_rate, name='dropout_fc1'))
    
    model.add(layers.Dense(256, activation='relu', name='fc2'))
    model.add(layers.BatchNormalization(name='bn_fc2'))
    model.add(layers.Dropout(dropout_rate, name='dropout_fc2'))
    
    # Output layer
    model.add(layers.Dense(num_classes, activation='softmax', name='output'))
    
    return model

# Create the model
model = build_custom_cnn()
print("\nModel created successfully!")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Model compiled successfully!")

# Display model architecture
model.summary()

# Early Stopping: Stop training if validation loss doesn't improve
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

# Reduce Learning Rate: Reduce LR when validation loss plateaus
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

# Model Checkpoint: Save the best model
checkpoint = ModelCheckpoint(
    'best_brain_tumor_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

callbacks = [early_stop, reduce_lr, checkpoint]
print("\nCallbacks configured!")

print("\nStarting training...\n")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

print("\nTraining completed!")

def plot_history(history):
    """Plot training and validation accuracy and loss"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # Plot Loss
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Training history plot saved as 'training_history.png'")

plot_history(history)

print("\nEvaluating model on validation set...")

val_loss, val_accuracy = model.evaluate(val_generator, verbose=1)


print("FINAL RESULTS")

print(f"Validation Loss:     {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")



