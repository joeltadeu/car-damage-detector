"""
train.py
--------
Two-phase fine-tuning of MobileNetV2 on the CarDD dataset using
TensorFlow / Keras. Trains natively in TF so no weight transfer
is needed when exporting to TFLite.

Phase 1 (10 epochs): Train classifier head only. Backbone frozen.
Phase 2 (10 epochs): Fine-tune top 30 backbone layers with small LR.

Usage:
    python train.py

Output:
    best_keras_model.h5  — best checkpoint by val_accuracy
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Configuration ──────────────────────────────────────────────────────────
DATA_DIR   = "/home/joeltadeu/cardd_data"
OUTPUT_DIR = "/mnt/c/development/sourcecode/CarDD-USTC.github.io/code/CarDD_mobilenet"
MODEL_OUT  = f"{OUTPUT_DIR}/best_keras_model.h5"
IMG_SIZE   = 224
BATCH      = 32

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Data generators ────────────────────────────────────────────────────────
print("\n=== Loading data ===")
train_gen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    rotation_range=15,
    brightness_range=[0.7, 1.3],
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1
)
val_gen = ImageDataGenerator(rescale=1./255)

train_ds = train_gen.flow_from_directory(
    f"{DATA_DIR}/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode="categorical"
)
val_ds = val_gen.flow_from_directory(
    f"{DATA_DIR}/val",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode="categorical",
    shuffle=False
)

CLASSES = list(train_ds.class_indices.keys())
n_cls   = len(CLASSES)
print(f"Classes ({n_cls}): {train_ds.class_indices}")

# ── Class weights (compensate for imbalanced dataset) ─────────────────────
labels  = train_ds.classes
counts  = np.bincount(labels)
total   = len(labels)
weights = {i: total / (n_cls * counts[i]) for i in range(n_cls)}
print(f"Class weights: { {CLASSES[i]: f'{weights[i]:.2f}' for i in range(n_cls)} }")

# ── Build model ────────────────────────────────────────────────────────────
print("\n=== Building MobileNetV2 ===")
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # Phase 1: freeze backbone

inputs  = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x       = base_model(inputs, training=False)   # CRITICAL: training=False
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.Dropout(0.3)(x)
outputs = layers.Dense(n_cls, activation="softmax")(x)
model   = Model(inputs, outputs)

print(f"Total params:     {model.count_params():,}")
print(f"Trainable params: {sum([tf.size(v).numpy() for v in model.trainable_variables]):,}")

# ── Phase 1: Train head only ───────────────────────────────────────────────
print("\n=== Phase 1: Training head only (10 epochs) ===")
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    class_weight=weights
)

# ── Phase 2: Fine-tune top backbone layers ─────────────────────────────────
print("\n=== Phase 2: Fine-tuning top 30 backbone layers (10 epochs) ===")
base_model.trainable = True

# Keep early layers frozen — they contain generic low-level features
for layer in base_model.layers[:-30]:
    layer.trainable = False

trainable = sum([tf.size(v).numpy() for v in model.trainable_variables])
print(f"Trainable params in phase 2: {trainable:,}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),   # Much smaller LR for fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_OUT,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    class_weight=weights,
    callbacks=callbacks
)

best_acc = max(history.history["val_accuracy"])
print(f"\n=== Training complete ===")
print(f"Best val accuracy: {best_acc*100:.1f}%")
print(f"Model saved to: {MODEL_OUT}")
