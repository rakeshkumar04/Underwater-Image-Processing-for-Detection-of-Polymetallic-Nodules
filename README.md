# 🌊 Underwater Image Processing for Detection of Polymetallic Nodules

## 📌 Project Overview

Polymetallic nodules are valuable deep-sea mineral resources found on the ocean seabed. Detecting them underwater is extremely challenging due to:

* Low visibility conditions
* Non-uniform illumination
* Light absorption & scattering
* Complex seabed textures

This project proposes an **end-to-end Machine Learning + Deep Learning pipeline** to enhance underwater images and accurately detect polymetallic nodules.

The system integrates **classification, enhancement, and object detection** into a single automated workflow to support deep-sea mineral exploration.

---

## 🧠 Proposed Framework

The project is divided into **three major processing stages**:

### 1️⃣ Image Recognition (Classification)

An **SVM (Support Vector Machine)** classifier is used to categorize underwater images into four classes:

* Uniform Illuminated Images
* Low Illuminated Images
* Disturbed Images
* Ground Nodules

This classification enables **targeted preprocessing** instead of applying the same enhancement to all images.

---

### 2️⃣ Image Enhancement (Boosting Low-Light Images)

Low-illuminated images are enhanced using a **CNN-based enhancement model**.

#### Why CNN Enhancement?

Traditional enhancement like **CLAHE** often:

* Over-amplifies noise
* Loses structural details
* Distorts textures

The CNN model:

* Preserves edge details
* Improves visibility
* Retains seabed structure
* Produces clearer nodule boundaries

---

### 3️⃣ Object Detection

Enhanced and classified images are passed to a **YOLOv5 object detection model** trained on a custom underwater dataset.

Detection capabilities include:

* Nodule localization
* Bounding box generation
* Multi-condition detection
* Real-time performance potential

---

## ⚙️ Complete Processing Pipeline

```
Input Underwater Image
        │
        ▼
SVM Classification
        │
        ├── Uniform → Detection
        ├── Disturbed → Detection
        ├── Ground → Detection
        └── Low-Light → CNN Enhancement → Detection
                                   │
                                   ▼
                           YOLOv5 Detection
                                   │
                                   ▼
                         Detected Nodules Output
```

---

## 📊 Model Comparison

| Module         | Technique Used | Key Outcome                            |
| -------------- | -------------- | -------------------------------------- |
| Classification | SVM            | High classification accuracy           |
| Enhancement    | CNN            | Superior edge & visibility improvement |
| Detection      | YOLOv5         | High precision nodule localization     |

---

## 📁 Project File Structure

```
Underwater-Nodule-Detection/
│
├── dataset/
│   ├── raw_images/
│   ├── classified_images/
│   └── enhanced_images/
│
├── svm_classification/
│   ├── train_svm.py
│   ├── test_svm.py
│   └── feature_extraction.py
│
├── cnn_enhancement/
│   ├── model.py
│   ├── train.py
│   ├── enhance.py
│   └── utils.py
│
├── yolo_detection/
│   ├── dataset.yaml
│   ├── train.py
│   ├── detect.py
│   └── weights/
│
├── results/
│   ├── classification_output/
│   ├── enhanced_output/
│   └── detection_output/
│
├── comparison/
│   └── performance_metrics.xlsx
│
├── main_pipeline.py
├── requirements.txt
└── README.md
```

---

## 🔬 Research Contribution

This work introduces:

* Multi-stage automated detection pipeline
* Targeted enhancement using classification
* CNN enhancement outperforming CLAHE
* Custom-trained YOLOv5 underwater detector
* Comparative experimental validation

It simplifies underwater mineral prospecting by improving:

* Detection accuracy
* Processing efficiency
* Visual interpretability

---

## 📄 Research Paper

You can read the full research paper here:
https://eudl.eu/doi/10.4108/eai.28-4-2025.2357950

---

## 🛠️ Technologies Used

* Python
* OpenCV
* Scikit-learn (SVM)
* TensorFlow / PyTorch (CNN)
* YOLOv5
* NumPy & Pandas
* Matplotlib

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/rakeshkumar04/Underwater-Image-Processing-for-Detection-of-Polymetallic-Nodules.git
cd Underwater-Image-Processing-for-Detection-of-Polymetallic-Nodules
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run Full Pipeline

```bash
python main_pipeline.py
```



---

## 🤝 Acknowledgment

This project contributes toward advancing **AI-driven deep-sea mining exploration** by automating polymetallic nodule detection under challenging underwater environments.



---

⭐ If you found this project useful, consider starring the repository!
