# Video Surveillance and Abnormal Movement Detection Using YOLO and SSD

## 1. Project Overview

This project focuses on developing an intelligent video surveillance system using deep learning and computer vision techniques to detect objects and analyze potentially abnormal movement patterns in surveillance footage.

The project implements, trains, and evaluates two different deep learning-based object detection architectures:

- YOLOv8 (You Only Look Once)
- SSD (Single Shot MultiBox Detector)

The system uses OpenCV for video processing and deep learning models for object detection and surveillance analysis.

## 2. Project Implementations

### A. YOLOv8 – You Only Look Once

YOLOv8 is used for real-time object detection and video surveillance processing.

Key implementation areas:

- Object and person detection.
- Real-time webcam detection.
- Surveillance video processing.
- Dataset preprocessing and frame extraction.
- Model training and evaluation.
- Detection confidence analysis.
- Speed and performance evaluation.

### B. SSD – Single Shot MultiBox Detector

SSD is implemented as a single-stage object detection architecture for detecting and localizing objects in images and video footage.

Key implementation areas:

- Object detection and localization.
- Dataset preprocessing.
- Model training and testing.
- Detection performance evaluation.
- Comparison of detection results.

## 3. Datasets

The project uses the following publicly available datasets for object detection and surveillance activity analysis.

### A. DCSASS – Surveillance Anomaly Detection Dataset

**Source:** [Kaggle – DCSASS Dataset](https://www.kaggle.com/datasets/mateohervas/dcsass-dataset)

This dataset contains normal and abnormal surveillance videos, including activities such as:

- Robbery
- Stealing
- Shoplifting
- Fighting
- Assault
- Other anomalous activities

It provides video samples for studying abnormal activity detection in surveillance environments.

### B. Open Images – Bus Trucks

**Source:** [Kaggle – Open Images Bus Trucks](https://www.kaggle.com/datasets/sixhky/open-images-bus-trucks)

This dataset contains images of buses and trucks and is used for object detection experiments.

**Note:** Dataset files are not included in this repository because of their storage requirements. They can be downloaded from the original Kaggle sources.

## 4. Technologies and Tools

- Python
- YOLOv8 (Ultralytics)
- Single Shot MultiBox Detector (SSD)
- OpenCV
- PyTorch
- NumPy
- Matplotlib
- Computer Vision
- Deep Learning

## 5. Repository Structure

```text
Minor-Project/
│
├── YOLOPROJ/
│   ├── src/
│   ├── models/
│   └── other project files
│
├── SSDPROJ/
│   ├── src/
│   ├── models/
│   └── other project files
│
├── README.md
└── .gitignore
```

## 6. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/sranjan09/Minor-Project.git
```

### Step 2: Navigate to the Project

```bash
cd Minor-Project
```

### Step 3: Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```powershell
.\venv\Scripts\activate
```

### Step 4: Install Dependencies

Navigate to the relevant project directory and install its dependencies.

If a requirements.txt file is available:

```bash
pip install -r requirements.txt
```

For the YOLO implementation, the primary dependencies include:

```bash
pip install ultralytics opencv-python numpy matplotlib
```

Install any additional SSD-specific dependencies required by its implementation.

### Step 5: Download the Datasets

Download the required datasets from the Kaggle links provided above.

Arrange the downloaded data according to the input folder paths configured in the respective Python scripts.

## 7. Running the Project

### YOLO Implementation

Navigate to the YOLO project:

```bash
cd YOLOPROJ
```

Run webcam detection:

```bash
python src/yolo_webcam.py
```

Run dataset preprocessing:

```bash
python src/create_dataset.py
```

Run model training:

```bash
python src/train.py
```

Run video detection:

```bash
python src/detection.py
```

### SSD Implementation

Navigate to the SSD project:

```bash
cd SSDPROJ
```

Run the appropriate training, detection and evaluation scripts available in its `src` directory.

Refer to the individual Python scripts for their input paths and execution requirements.

## 8. Model Training and Evaluation

Both implementations include model training and evaluation as part of the project development.

The evaluation process focuses on:

- Object detection performance.
- Detection confidence.
- Processing speed and FPS.
- Model prediction results.
- Performance analysis.

## 9. Project Objectives

- Develop computer vision-based surveillance solutions.
- Implement and evaluate different object detection architectures.
- Analyze video footage using deep learning.
- Explore abnormal movement and activity detection.
- Study the performance of YOLOv8 and SSD architectures.

## 10. Future Enhancements

- Advanced abnormal activity classification.
- Multi-object tracking.
- Improved movement pattern analysis.
- Real-time surveillance alerts.
- Comparative evaluation of detection architectures.
- Web-based surveillance monitoring dashboard.

## 11. Author

**GitHub:** [sranjan09](https://github.com/sranjan09)

---

_This project is developed as an academic project exploring deep learning, computer vision, object detection and intelligent video surveillance._
