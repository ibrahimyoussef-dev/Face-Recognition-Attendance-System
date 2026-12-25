# Face Recognition Attendance System

A real-time Face Recognition Attendance System built using Deep Learning and Machine Learning techniques to automate student attendance tracking.

The system uses **MTCNN** for face detection, **FaceNet** for face feature extraction, and compares **SVM** and **KNN** classifiers to recognize registered students.

## Project Overview

This project provides an automated attendance system that identifies registered students through a webcam and records their attendance in an SQLite database.

It also generates an Excel attendance sheet and displays student information after successful recognition.

## Technologies Used

- **Python** – Main programming language.
- **MTCNN** – Face detection and alignment.
- **FaceNet** – Face feature extraction using pretrained VGGFace2 weights.
- **SVM** – Support Vector Machine classifier.
- **KNN** – K-Nearest Neighbors classifier.
- **OpenCV** – Webcam access and image processing.
- **PyTorch** – Deep Learning framework.
- **Scikit-learn** – Machine Learning models and evaluation.
- **SQLite** – Student and attendance data storage.
- **OpenPyXL** – Excel attendance sheet generation.
- **Matplotlib** – Confusion matrix visualization.

## System Workflow

1. **Student Registration:** Register students and capture face images using a webcam.
2. **Face Detection:** Detect faces using MTCNN.
3. **Feature Extraction:** Extract 512-dimensional face embeddings using FaceNet.
4. **Model Training:** Train and compare SVM and KNN classifiers.
5. **Model Evaluation:** Evaluate both classifiers using accuracy, classification reports, and confusion matrices.
6. **Face Recognition:** Recognize students in real time using a webcam.
7. **Attendance Recording:** Record each recognized student once per day.
8. **Excel Export:** Generate an attendance sheet containing attendance and absence records.

## Project Structure

```text
Face-Recognition-Attendance-System/
│
├── 1_register.py
├── 2_train.py
├── 3_attendance.py
├── common.py
├── db.py
├── requirements.txt
├── .gitignore
│
├── confusion_KNN.png
└── confusion_SVM.png
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ibrahimyoussef-dev/Face-Recognition-Attendance-System.git
```

Navigate to the project directory:

```bash
cd Face-Recognition-Attendance-System
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Run the scripts in the following order:

**1. Register Students**

```bash
python 1_register.py
```

**2. Train and Evaluate Models**

```bash
python 2_train.py
```

This step trains both SVM and KNN models, compares their performance, and saves the selected model as `model.joblib`.

**3. Start Attendance System**

```bash
python 3_attendance.py
```

The webcam will start recognizing registered students and recording attendance.

Press `q` to finish.

## Model Evaluation

The project compares two classification algorithms:

- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

The evaluation includes:

- Accuracy Score
- Classification Report
- Confusion Matrix

### KNN Confusion Matrix

![KNN Confusion Matrix](confusion_KNN.png)

### SVM Confusion Matrix

![SVM Confusion Matrix](confusion_SVM.png)

## Privacy and Data

Student face images, personal information, databases, attendance records, and trained model files are not included in this public repository.

These files are generated locally during registration, training, and attendance operations.

## Notes and Limitations

- Recognition performance depends on image quality, lighting, and training data.
- The system requires registered student images before training.
- Model evaluation results may vary depending on the dataset.
- The system is intended as an academic project and should be validated before real-world deployment.

## Author

**Ibrahim Youssef**

Artificial Intelligence Student | Aspiring Machine Learning Engineer

[GitHub Profile](https://github.com/ibrahimyoussef-dev)
