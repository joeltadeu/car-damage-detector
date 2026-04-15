# Car Damage Detection — Android App

An end-to-end AI project that classifies car damage from photos on an Android device. The model runs fully on-device with no internet connection required, returning results in under 20 milliseconds.

---

## Demo

| Input | Result |
|-------|--------|
| Photo of a car with flat tyres | **Tire Flat — 99.3%** |
| Photo of a dented panel | **Dent — 94.2%** |
| Photo of shattered glass | **Glass Shatter — 86.2%** |

---

## Damage Categories

The model classifies six types of exterior car damage:

- **Dent** — panel deformation from impact
- **Scratch** — surface paint damage
- **Crack** — structural cracks in bodywork
- **Glass Shatter** — broken windows or windscreen
- **Lamp Broken** — damaged headlight or taillight
- **Tire Flat** — deflated or punctured tyre

---

## How It Works

```
CarDD Dataset (9,000+ images)
        ↓
  prepare_data.py          — organises images into per-class folders
        ↓
    train.py               — fine-tunes MobileNetV2 on CarDD (Keras/TF)
        ↓
  export_tflite.py         — converts best checkpoint to TFLite (.tflite)
        ↓
  Android App              — loads model, classifies photos from camera or gallery
```

---

## Research Background

This project is based on the paper:

> **CarDD: A New Dataset for Vision-based Car Damage Detection**
> Xinkuang Wang, Wenjing Li, Zhongcheng Wu
> *IEEE Transactions on Intelligent Transportation Systems, 2023*
> DOI: [10.1109/TITS.2023.3258480](https://doi.org/10.1109/TITS.2023.3258480)

The paper introduces CarDD — the first publicly available large-scale dataset for car damage detection and instance segmentation. It covers six damage categories across 4,000 high-resolution images with over 9,000 annotated instances, labelled according to real insurance claim standards by professionals from Ping An Insurance Company.

---

## Repository Structure

```
cardd-damage-detector/
│
├── model/                        # Python training pipeline
│   ├── prepare_data.py           # Organise CarDD images into class folders
│   ├── train.py                  # Two-phase MobileNetV2 fine-tuning
│   └── export_tflite.py          # Convert Keras model to TFLite
│
├── android/                      # Android Studio project (Java)
│   ├── app/
│   │   └── src/main/
│   │       ├── assets/           # Place cardd_model.tflite here
│   │       ├── java/com/cardd/detector/
│   │       │   ├── DamageClassifier.java
│   │       │   └── MainActivity.java
│   │       ├── res/layout/
│   │       │   └── activity_main.xml
│   │       └── AndroidManifest.xml
│   └── build.gradle.kts
│
├── docs/
│   └── TROUBLESHOOTING.md        # Common issues and solutions
│
└── README.md
```

---

## Part 1 — Dataset Setup

### Download the Dataset

The CarDD dataset must be downloaded separately from the project website:

**Dataset download:** [https://cardd-ustc.github.io/](https://cardd-ustc.github.io/)

Click the Google Drive link on the project page. The download is approximately 2.8 GB.

### Which Folders You Need

After downloading, you will find two top-level folders. **You only need `CarDD_COCO`** for this project:

```
CarDD_COCO/                   ← USE THIS
  annotations/
    instances_train2017.json
    instances_val2017.json
    instances_test2017.json
  train2017/                  # 2,816 training images
  val2017/                    # 810 validation images
  test2017/                   # 374 test images

CarDD_SOD/                    ← NOT NEEDED (salient object detection only)
```

### Place the Dataset

Copy `CarDD_COCO` into the detection folder of the repo so the paths match the scripts:

```
CarDD-USTC.github.io/code/CarDD_detection/data/CarDD/
  annotations/
  train2017/
  val2017/
  test2017/
```

> **WSL users:** If your data is on a Windows drive (`/mnt/c/...`), copy it to your Linux home directory before training. Cross-filesystem I/O is significantly slower and can make training appear frozen.
> ```bash
> cp -r /mnt/c/path/to/cardd_data ~/cardd_data
> ```

---

## Part 2 — Environment Setup

### Requirements

- Ubuntu / Debian Linux (or WSL2 on Windows)
- NVIDIA GPU with CUDA support (recommended)
- Python 3.8
- ~5 GB free disk space for dependencies

### Install Miniconda

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
bash miniconda.sh
# Accept all defaults, type 'yes' when asked to run conda init
# Then close and reopen your terminal

conda --version   # verify
```

### Create the Environment

```bash
conda create -n cardd python=3.8 -y
conda activate cardd
```

### Install Dependencies

```bash
# PyTorch (CUDA 11.0 — adjust if your CUDA version differs)
pip install torch==1.7.0+cu110 torchvision==0.8.1+cu110 \
  -f https://download.pytorch.org/whl/torch_stable.html

# TensorFlow and supporting libraries
pip install tensorflow==2.13.0
pip install numpy==1.21.0 matplotlib scipy Pillow pycocotools onnx onnxruntime
pip install yapf==0.40.1
```

Verify the setup:

```bash
python -c "
import torch, tensorflow as tf
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('TensorFlow:', tf.__version__)
"
```

---

## Part 3 — Training the Model

### Step 1 — Prepare the Data

```bash
conda activate cardd
cd model/
python prepare_data.py
```

This reads the COCO JSON annotations and copies images into per-class folders under `~/cardd_data/`. For each image that has multiple damage annotations, the most frequently annotated class wins (dominant class assignment).

Expected output:

```
=== Organising images by dominant class ===

Class distribution:
  train:
    dent           : 967 images
    scratch        : 1074 images
    crack          : 141 images
    glass_shatter  : 391 images
    lamp_broken    : 70 images
    tire_flat      : 173 images
  val:
    ...
```

### Step 2 — Train

```bash
python train.py
```

Training runs for 20 epochs in two phases:

- **Phase 1 (epochs 1–10):** Only the classification head is trained. The MobileNetV2 backbone is frozen with `training=False`. Learning rate: `1e-3`.
- **Phase 2 (epochs 11–20):** The top 30 backbone layers are unfrozen and fine-tuned. Learning rate: `1e-5`.

Class weights are applied automatically to compensate for the imbalanced dataset (scratch has 15× more images than lamp_broken).

Expected training time: ~20–30 minutes on an RTX 3070 Ti. The best checkpoint is saved automatically as `best_keras_model.h5`.

Expected results:

```
=== Phase 1: Training head only (10 epochs) ===
Epoch 1/10 — val_accuracy: 0.60
...
=== Phase 2: Fine-tuning top 30 backbone layers (10 epochs) ===
Epoch 1/10 — val_accuracy improved to 0.78, saving model
...
Best val accuracy: 83.1%
```

### Step 3 — Export to TFLite

```bash
python export_tflite.py
```

This loads `best_keras_model.h5` and converts it to a TFLite INT8 model. It then runs a quick sanity check — one image per class — so you can verify the model is working before deploying it to Android.

Expected output:

```
=== Converting to TFLite ===
Saved: .../cardd_model.tflite  (2.51 MB)

=== Testing one image per class ===
  [crack          ] -> scratch         64.5%  WRONG (got scratch)
  [dent           ] -> dent            94.2%  OK
  [glass_shatter  ] -> glass_shatter   86.2%  OK
  [lamp_broken    ] -> glass_shatter   52.2%  WRONG (got glass_shatter)
  [scratch        ] -> scratch         79.6%  OK
  [tire_flat      ] -> tire_flat       99.3%  OK
```

> Crack and Lamp Broken are the hardest classes — both are visually similar to Scratch and Glass Shatter respectively. This is consistent with the original paper findings.

---

## Part 4 — Android App

### Prerequisites

- Android Studio (latest)
- Android device or emulator with API 24+

### Setup Steps

**1. Copy the model into the app assets:**

```
android/app/src/main/assets/cardd_model.tflite
```

If the `assets/` folder does not exist, create it by right-clicking `src/main` in Android Studio → New → Directory → `assets`.

**2. Open the project in Android Studio:**

```
File → Open → select the android/ folder
```

**3. Sync Gradle** — Android Studio will prompt automatically. Click **Sync Now**.

**4. Run the app** — connect your device via USB with USB Debugging enabled, then click the green Run button.

### App Usage

- Tap **Take Photo** to capture a new image with the camera
- Tap **Choose from Gallery** to select an existing photo
- The app displays the predicted damage class and confidence score for all six categories

### Key Implementation Notes

**Normalisation** — the model was trained with `rescale=1./255`, so in `DamageClassifier.java` each pixel channel is divided by 255.0. Do not use ImageNet mean/std normalisation with this model.

**Class order** — Keras `ImageDataGenerator` assigns classes alphabetically. The `CLASSES` array in `DamageClassifier.java` must match this order exactly:

```java
private static final String[] CLASSES = {
    "Crack", "Dent", "Glass Shatter", "Lamp Broken", "Scratch", "Tire Flat"
};
```

---

## Model Details

| Property | Value |
|----------|-------|
| Architecture | MobileNetV2 |
| Input size | 224 × 224 × 3 |
| Input normalisation | Divide by 255.0 (range 0–1) |
| Output | Softmax over 6 classes |
| Model size | 2.51 MB |
| Inference time | ~16 ms on modern Android CPU |
| Training framework | TensorFlow / Keras 2.13 |
| Mobile runtime | TensorFlow Lite 2.16.1 |

---

## Dependencies

### Python (model training)

| Package | Version | Purpose |
|---------|---------|---------|
| tensorflow | 2.13.0 | Training and TFLite conversion |
| torch | 1.7.0+cu110 | Data utilities |
| numpy | 1.21.0 | Array operations |
| Pillow | latest | Image loading |
| pycocotools | latest | COCO annotation parsing |
| onnx / onnxruntime | latest | Model verification |

### Android

| Library | Version | Purpose |
|---------|---------|---------|
| tensorflow-lite | 2.16.1 | On-device inference |
| camera-camera2 | 1.3.0 | Camera capture |
| camera-lifecycle | 1.3.0 | Camera lifecycle management |
| camera-view | 1.3.0 | Camera preview UI |

---

## References

- **CarDD Paper:** Wang, X., Li, W., & Wu, Z. (2023). CarDD: A New Dataset for Vision-Based Car Damage Detection. *IEEE Transactions on Intelligent Transportation Systems*, 24(7), 7202–7214. [https://doi.org/10.1109/TITS.2023.3258480](https://doi.org/10.1109/TITS.2023.3258480)
- **CarDD Project Page & Dataset:** [https://cardd-ustc.github.io/](https://cardd-ustc.github.io/)
- **CarDD GitHub:** [https://github.com/CarDD-USTC/CarDD-USTC.github.io](https://github.com/CarDD-USTC/CarDD-USTC.github.io)
- **MobileNetV2 Paper:** Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR 2018*.
- **TensorFlow Lite:** [https://www.tensorflow.org/lite](https://www.tensorflow.org/lite)

---

## License

The code in this repository is released under the MIT License.

The CarDD dataset is subject to the terms of Flickr and Shutterstock and is available for non-commercial research and educational purposes only. See [https://cardd-ustc.github.io/](https://cardd-ustc.github.io/) for full terms.
