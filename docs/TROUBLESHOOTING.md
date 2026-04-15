# Troubleshooting

Common issues encountered during setup, training, and deployment.

---

## Environment

**`conda` command not found after installation**
Run `source ~/miniconda3/etc/profile.d/conda.sh` then reopen your terminal. If that fails, find conda with `find ~ -name "conda" -type f`.

**Running as root — conda environment not found**
Use the full Python path instead of activating the environment:
```bash
/home/YOUR_USER/miniconda3/envs/cardd/bin/python train.py
```

---

## Training

**Training appears frozen — no output for several minutes**
Your data is on a Windows drive accessed via WSL (`/mnt/c/...`). Cross-filesystem I/O is very slow. Copy data to the native Linux filesystem:
```bash
cp -r /mnt/c/path/to/data ~/cardd_data
```
Then update `DATA_DIR` in `train.py` to point to `~/cardd_data`.

**Validation accuracy stuck at ~33% in Keras**
The backbone is being called with `training=True`, which forces BatchNorm layers to update their running statistics. This breaks inference. Always use:
```python
x = base_model(inputs, training=False)  # CRITICAL
```

**`mim install mmdet` fails with pip resolver error**
MIM is incompatible with newer pip versions. Use:
```bash
pip install mmdet==2.14.0 --no-build-isolation
```

**`yapf` FormatCode error during training**
```bash
pip install yapf==0.40.1
```

---

## TFLite Export

**`FusedBatchNormV3` error during TFLite conversion**
The model is being exported in training mode. Two fixes required:
1. Call backbone with `training=False`
2. Add `SELECT_TF_OPS` to the converter:
```python
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]
```

**`onnx2tf` crashes with missing modules**
`onnx2tf` has broken transitive dependencies on Python 3.8. Do not use it. The `export_tflite.py` script in this repo uses direct Keras-to-TFLite conversion which avoids this entirely.

---

## Android

**Namespace conflict — `tensorflow-lite:2.13.0`**
```
Namespace 'org.tensorflow.lite' is used in multiple modules
```
Use version 2.16.1 instead:
```kotlin
implementation("org.tensorflow:tensorflow-lite:2.16.1")
```

**`package org.tensorflow.lite.support.common does not exist`**
Remove the `tensorflow-lite-support` dependency and load the model manually using `AssetFileDescriptor` and `FileChannel`. See `DamageClassifier.java` for the correct implementation.

**Wrong class predictions — high confidence on wrong class**
The `CLASSES` array order must be alphabetical to match Keras `ImageDataGenerator`. The correct order is:
```java
{ "Crack", "Dent", "Glass Shatter", "Lamp Broken", "Scratch", "Tire Flat" }
```

**Model classifying everything as scratch**
The model was trained using `rescale=1./255`. Do not apply ImageNet mean/std normalisation. In `DamageClassifier.java` use:
```java
input[0][y][x][0] = ((px >> 16) & 0xFF) / 255.0f;
input[0][y][x][1] = ((px >> 8)  & 0xFF) / 255.0f;
input[0][y][x][2] = ( px        & 0xFF) / 255.0f;
```

**`Manifest merger failed` on build**
Add `tools:replace="android:fullBackupContent"` to the `<application>` tag in `AndroidManifest.xml`.

**`adb` not found on Windows**
Add the Android SDK platform-tools to your PATH:
```
C:\Users\YOUR_USER\AppData\Local\Android\Sdk\platform-tools
```
Then reopen Command Prompt and run `adb devices`.
