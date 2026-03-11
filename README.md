# 🧠 Brain Tumor MRI Detection using CNN

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-alielhadad11-black.svg)](https://github.com/alielhadad11)

A deep learning project that classifies brain MRI scans into tumor categories using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

---

## 📸 Sample Output

> Training/Validation Accuracy and Loss curves are plotted after training using Matplotlib.

---

## 📁 Project Structure

```
brain-tumor-detection/
│
├── brain_tumor_detection.py   # Main model training script
├── requirements.txt           # Required dependencies
├── .gitignore                 # Files to ignore in git
└── README.md                  # Project documentation
```

---

## 🗂️ Dataset

This project uses the **Brain Tumor MRI Dataset** from Kaggle.

- 📦 Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- The dataset contains MRI images divided into 4 classes:

| Class | Description |
|---|---|
| `glioma` | A type of tumor that occurs in the brain and spinal cord |
| `meningioma` | A tumor that arises from the meninges |
| `notumor` | Healthy brain MRI with no tumor |
| `pituitary` | A tumor that forms in the pituitary gland |

### Download the dataset
```bash
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
unzip brain-tumor-mri-dataset.zip
```
Or download manually from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and place it in your local directory.

---

## 🧠 Model Architecture

```
Input (150 × 150 × 3)
    │
    ├── Block 1: Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
    │
    ├── Block 2: Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
    │
    ├── Block 3: Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
    │
    ├── Block 4: Conv2D(256) → BatchNorm → MaxPool → Dropout(0.5)
    │
    ├── Flatten
    │
    ├── Dense(512, ReLU) → BatchNorm → Dropout(0.5)
    │
    └── Dense(4, Softmax)  ← output layer (4 classes)
```

---

## ⚙️ Configuration

| Parameter | Value |
|---|---|
| Image Size | 150 × 150 |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Categorical Crossentropy |
| Epochs | 10 (with early stopping) |
| Validation Split | 20% |

---

## 🔧 Data Augmentation

Training images are augmented with the following techniques to improve generalization:

| Technique | Value |
|---|---|
| Rotation | ±15° |
| Width Shift | 10% |
| Height Shift | 10% |
| Shear | 10% |
| Zoom | 10% |
| Horizontal Flip | True |
| Fill Mode | Nearest |

---

## 📊 Callbacks

| Callback | Configuration | Purpose |
|---|---|---|
| `EarlyStopping` | patience=5, monitor=val_accuracy | Stops training when accuracy stops improving |
| `ReduceLROnPlateau` | patience=3, factor=0.2, min_lr=0.0001 | Reduces learning rate when loss plateaus |

---

## 📦 Installation

### 1. Clone the repository
```bash
git clone https://github.com/alielhadad11/brain-tumor-detection.git
cd brain-tumor-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and update the paths in `brain_tumor_detection.py`:
```python
TRAIN_DATA = "path/to/your/Training"
TEST_DATA  = "path/to/your/Testing"
```

### 4. Run the model
```bash
python brain_tumor_detection.py
```

---

## 📈 Output

The script will:
1. ✅ Print dataset information (classes, sample counts)
2. ✅ Display full model summary
3. ✅ Train the model with live progress per epoch
4. ✅ Print final test accuracy and loss
5. ✅ Plot training/validation accuracy and loss curves

---

## 💾 Save the Model

To save the trained model, uncomment the last line in `main()`:
```python
model.save('brain_tumor_detection_cnn_model.h5')
```

---

## 🛠️ Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Pandas
- Matplotlib
- Pillow
- scikit-learn

Install all with:
```bash
pip install -r requirements.txt
```

---

## 📌 Notes

- A **GPU** is recommended for faster training but not required
- The dataset is **not included** in this repo due to size — download it from Kaggle
- Model achieves good accuracy with only 10 epochs thanks to BatchNormalization and Dropout regularization

---

## 👤 Author

**Ali Elhadad**
- 🐙 GitHub: [@alielhadad11](https://github.com/alielhadad11)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
