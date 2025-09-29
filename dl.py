"""
Plant Species Mapping from Aerial Images using CNN
Dataset: EuroSAT (Sentinel-2 Satellite Images)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 70)
print("PLANT SPECIES MAPPING FROM AERIAL IMAGES USING CNN")
print("=" * 70)
print()

# ============================================================================
# 1. GENERATE SYNTHETIC DATASET (Simulating EuroSAT dataset)
# ============================================================================
print("📦 Generating Synthetic Dataset...")
print("-" * 70)

# Dataset parameters
NUM_CLASSES = 5
CLASS_NAMES = ['Forest', 'Grassland', 'Cropland', 'Urban Vegetation', 'Wetland']
IMG_HEIGHT, IMG_WIDTH = 64, 64  # Reduced size for faster training
CHANNELS = 3

# Generate synthetic data
TRAIN_SIZE = 1000
VAL_SIZE = 200
TEST_SIZE = 200

def generate_synthetic_data(num_samples, num_classes):
    """Generate synthetic aerial image data"""
    X = np.random.rand(num_samples, IMG_HEIGHT, IMG_WIDTH, CHANNELS).astype('float32')
    y = np.random.randint(0, num_classes, num_samples)
    
    # Add some pattern to make classes slightly distinguishable
    for i in range(num_samples):
        class_idx = y[i]
        # Add class-specific color bias
        if class_idx == 0:  # Forest - greenish
            X[i, :, :, 1] += 0.2
        elif class_idx == 1:  # Grassland - light green
            X[i, :, :, 1] += 0.15
            X[i, :, :, 0] += 0.1
        elif class_idx == 2:  # Cropland - yellow-brown
            X[i, :, :, 0] += 0.15
            X[i, :, :, 1] += 0.1
        elif class_idx == 3:  # Urban - gray
            X[i] += 0.1
        else:  # Wetland - blue-green
            X[i, :, :, 2] += 0.15
            X[i, :, :, 1] += 0.1
    
    X = np.clip(X, 0, 1)
    return X, y

# Generate datasets
X_train, y_train = generate_synthetic_data(TRAIN_SIZE, NUM_CLASSES)
X_val, y_val = generate_synthetic_data(VAL_SIZE, NUM_CLASSES)
X_test, y_test = generate_synthetic_data(TEST_SIZE, NUM_CLASSES)

print(f"Training samples:   {X_train.shape[0]}")
print(f"Validation samples: {X_val.shape[0]}")
print(f"Test samples:       {X_test.shape[0]}")
print(f"Image shape:        {X_train.shape[1:]}")
print(f"Number of classes:  {NUM_CLASSES}")
print(f"Classes:            {', '.join(CLASS_NAMES)}")
print()

# ============================================================================
# 2. BUILD CNN MODEL
# ============================================================================
print("🏗️  Building CNN Model...")
print("-" * 70)

model = keras.Sequential([
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS)),
    layers.MaxPooling2D((2, 2)),
    
    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Third Convolutional Block
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Flatten and Dense Layers
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()
print()

# ============================================================================
# 3. TRAIN MODEL
# ============================================================================
print("🚀 Training Model...")
print("-" * 70)

EPOCHS = 10
BATCH_SIZE = 32

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    verbose=1
)

print()
print("✅ Training completed!")
print()

# ============================================================================
# 4. EVALUATE MODEL
# ============================================================================
print("📊 Evaluating Model on Test Set...")
print("-" * 70)

# Evaluate on test set
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print()

# Get predictions
y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# ============================================================================
# 5. DETAILED METRICS
# ============================================================================
print("📈 Classification Report")
print("=" * 70)
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

# Confusion Matrix
print("\n🔢 Confusion Matrix")
print("=" * 70)
cm = confusion_matrix(y_test, y_pred)
print("\nRows: True Labels | Columns: Predicted Labels\n")

# Print confusion matrix with class names
print(f"{'':15}", end='')
for name in CLASS_NAMES:
    print(f"{name[:12]:>12}", end='')
print()

for i, name in enumerate(CLASS_NAMES):
    print(f"{name:15}", end='')
    for j in range(NUM_CLASSES):
        print(f"{cm[i][j]:>12}", end='')
    print()

print()

# Per-class accuracy
print("📌 Per-Class Accuracy")
print("-" * 70)
class_correct = np.diag(cm)
class_total = np.sum(cm, axis=1)
for i, name in enumerate(CLASS_NAMES):
    acc = class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    print(f"{name:20} {acc:.4f} ({acc*100:.2f}%)")

print()

# ============================================================================
# 6. SAMPLE PREDICTIONS
# ============================================================================
print("🔍 Sample Predictions")
print("=" * 70)

# Show first 10 predictions
num_samples = min(10, len(X_test))
sample_indices = np.random.choice(len(X_test), num_samples, replace=False)

for idx in sample_indices:
    true_label = CLASS_NAMES[y_test[idx]]
    pred_label = CLASS_NAMES[y_pred[idx]]
    confidence = y_pred_probs[idx][y_pred[idx]] * 100
    correct = "✓" if y_test[idx] == y_pred[idx] else "✗"
    
    print(f"Sample {idx:3d}: True: {true_label:18} | Pred: {pred_label:18} | "
          f"Confidence: {confidence:5.2f}% | {correct}")

print()

# ============================================================================
# 7. TRAINING HISTORY SUMMARY
# ============================================================================
print("📉 Training History Summary")
print("=" * 70)
print(f"\nFinal Training Accuracy:   {history.history['accuracy'][-1]:.4f}")
print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Final Training Loss:       {history.history['loss'][-1]:.4f}")
print(f"Final Validation Loss:     {history.history['val_loss'][-1]:.4f}")

print("\n" + "=" * 70)
print("🎉 Plant Species Mapping Model - Complete!")
print("=" * 70)
print()
print("Dataset Info:")
print("  Source: EuroSAT Dataset (Sentinel-2 Satellite Images)")
print("  URL: https://github.com/phelber/eurosat")
print()
print("Note: This script uses synthetic data for demonstration.")
print("For real implementation, download EuroSAT dataset from the URL above.")
print()

# ============================================================================
# 8. OPTIONAL: SAVE MODEL
# ============================================================================
save_model = input("💾 Save model? (y/n): ").strip().lower()
if save_model == 'y':
    model.save('plant_species_cnn_model.h5')
    print("✅ Model saved as 'plant_species_cnn_model.h5'")
else:
    print("Model not saved.")

print("\n✨ Script execution completed!")