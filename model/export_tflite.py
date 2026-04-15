"""
export_tflite.py
----------------
Loads the best Keras checkpoint and converts it to TFLite INT8.

Because the model was trained natively in TensorFlow/Keras, no weight
transfer is needed — conversion is direct and lossless.

Usage:
    python export_tflite.py

Output:
    cardd_model.tflite  — ready to drop into Android assets/
"""

import os
import glob
import numpy as np
import tensorflow as tf
from PIL import Image

# ── Configuration ──────────────────────────────────────────────────────────
BASE       = "/mnt/c/development/sourcecode/CarDD-USTC.github.io/code/CarDD_mobilenet"
MODEL_H5   = f"{BASE}/best_keras_model.h5"
TFLITE_OUT = f"{BASE}/cardd_model.tflite"
DATA_DIR   = "/home/joeltadeu/cardd_data"

# Must match Keras ImageDataGenerator alphabetical class order
CLASSES = ["crack", "dent", "glass_shatter", "lamp_broken", "scratch", "tire_flat"]

# ── Load best model ────────────────────────────────────────────────────────
print("\n=== Loading best Keras model ===")
model = tf.keras.models.load_model(MODEL_H5)
print(f"Model loaded: {MODEL_H5}")

# ── Convert to TFLite ─────────────────────────────────────────────────────
print("\n=== Converting to TFLite ===")

# Force inference mode — critical for BatchNorm layers
tf.keras.backend.set_learning_phase(0)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# SELECT_TF_OPS required for any ops not natively supported by TFLite
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]

tflite_model = converter.convert()

with open(TFLITE_OUT, "wb") as f:
    f.write(tflite_model)

size_mb = len(tflite_model) / 1e6
print(f"Saved: {TFLITE_OUT}")
print(f"Size:  {size_mb:.2f} MB")

# ── Verify model ──────────────────────────────────────────────────────────
print("\n=== Verifying TFLite model ===")
interpreter = tf.lite.Interpreter(model_path=TFLITE_OUT)
interpreter.allocate_tensors()
inp_det = interpreter.get_input_details()
out_det = interpreter.get_output_details()

print(f"Input  shape: {inp_det[0]['shape']}")
print(f"Output shape: {out_det[0]['shape']}")
print(f"Classes:      {CLASSES}")

# ── Run inference on one image per class ──────────────────────────────────
print("\n=== Testing one image per class ===")
for cls in CLASSES:
    imgs = glob.glob(f"{DATA_DIR}/val/{cls}/*.jpg")[:1]
    if not imgs:
        print(f"  [{cls:15s}] no val images found")
        continue

    img = np.array(Image.open(imgs[0]).resize((224, 224))) / 255.0
    img = img.astype(np.float32)[np.newaxis]           # [1, 224, 224, 3]

    interpreter.set_tensor(inp_det[0]['index'], img)
    interpreter.invoke()
    out  = interpreter.get_tensor(out_det[0]['index'])[0]

    pred = CLASSES[np.argmax(out)]
    conf = out[np.argmax(out)] * 100
    ok   = "OK" if pred == cls else f"WRONG (got {pred})"
    print(f"  [{cls:15s}] -> {pred:15s} {conf:5.1f}%  {ok}")

print(f"\nDone! Copy {TFLITE_OUT} to your Android project assets/ folder.")
