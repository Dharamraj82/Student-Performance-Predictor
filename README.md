# Student Academic Performance Analysis and Prediction System

## Overview

The Student Academic Performance Analysis and Prediction System is a Machine Learning-based application developed using Python. The project predicts whether a student is likely to pass or fail based on academic and performance-related factors such as attendance, study hours, assignment scores, internal marks, and previous semester marks.

The project demonstrates the complete Machine Learning workflow, including data preprocessing, visualization, model training, evaluation, prediction, and graphical user interface development.

This project was developed as a Minor Project for the Master of Computer Applications (MCA) program.

---

## Objectives

* Analyze student academic performance data.
* Visualize relationships between different academic factors.
* Train multiple Machine Learning models.
* Compare model performance using evaluation metrics.
* Predict student performance using a trained model.
* Provide a user-friendly graphical interface for predictions.

---

## Features

### Data Processing

* Dataset loading and preprocessing
* Missing value analysis
* Data cleaning and preparation

### Data Visualization

* Attendance Distribution
* Pass vs Fail Distribution
* Correlation Heatmap
* Performance Analysis Charts

### Machine Learning Models

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* K-Nearest Neighbors (KNN)

### Model Evaluation

* Accuracy Score
* Precision Score
* Recall Score
* F1 Score
* Confusion Matrix
* Model Comparison

### Prediction System

* Student performance prediction
* Pass/Fail classification
* Model persistence using Joblib

### GUI Application

* User-friendly Tkinter interface
* Input form for student details
* Instant prediction generation

---

## Project Structure

```text
Student_Performance_Prediction
│
├── data
│   └── students.csv
│
├── src
│   ├── generate_dataset.py
│   ├── preprocess.py
│   ├── visualize.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── gui
│   └── app.py
│
├── models
│   └── student_model.pkl
│
├── results
│   ├── attendance_distribution.png
│   ├── pass_fail.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   └── model_comparison.csv
│
├── requirements.txt
└── README.md
```

---

## Technologies Used

### Programming Language

* Python 3.x

### Libraries

* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Joblib
* Tkinter

### Development Environment

* Visual Studio Code

---

## Machine Learning Workflow

### Step 1: Dataset Generation

A student dataset is generated containing:

* Student ID
* Attendance
* Study Hours
* Assignment Scores
* Internal Marks
* Previous Semester Marks
* Result (Pass/Fail)

### Step 2: Data Preprocessing

The dataset is loaded and inspected for:

* Missing values
* Data types
* Dataset structure

### Step 3: Data Visualization

Graphs are generated to understand patterns and relationships in student performance data.

### Step 4: Model Training

The dataset is split into training and testing sets.

The following algorithms are trained:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)

### Step 5: Model Evaluation

Each model is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score

A confusion matrix is generated for performance analysis.

### Step 6: Prediction

The best-performing model is saved and used to predict student performance based on user-provided inputs.

### Step 7: GUI Application

The graphical interface allows users to:

* Enter student details
* Generate predictions
* View results instantly

---

## Evaluation Metrics

The project compares multiple Machine Learning models using the following metrics:

### Accuracy

Measures the overall correctness of the model.

### Precision

Measures how many predicted positive cases are actually positive.

### Recall

Measures how many actual positive cases are correctly identified.

### F1 Score

The harmonic mean of Precision and Recall.

### Confusion Matrix

Provides a detailed summary of prediction performance.

---

## Installation

### Clone the Repository

```bash
git clone <repository-url>
cd Student_Performance_Prediction
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Generate Dataset

```bash
python src/generate_dataset.py
```

### Preprocess Data

```bash
python src/preprocess.py
```

### Generate Visualizations

```bash
python src/visualize.py
```

### Train Models

```bash
python src/train.py
```

### Evaluate Models

```bash
python src/evaluate.py
```

### Run Prediction Module

```bash
python src/predict.py
```

### Launch GUI

```bash
cd gui
python app.py
```

---

## Sample Input

```text
Attendance: 90
Study Hours: 5
Assignments: 85
Internal Marks: 80
Previous Semester Marks: 82
```

### Sample Output

```text
Prediction: PASS
```

---

## Learning Outcomes

Through this project, the following concepts were implemented and understood:

* Data Preprocessing
* Exploratory Data Analysis
* Machine Learning Classification
* Model Evaluation Techniques
* Confusion Matrix Analysis
* Feature Engineering
* Model Persistence
* GUI Development with Tkinter
* End-to-End Machine Learning Pipeline

---

## Experiment Mapping

### Experiment 1

Evaluating ML Models – Accuracy, Precision, Recall, F1-Score

Implemented using:

* Logistic Regression
* Decision Tree
* Random Forest
* KNN

Evaluation Metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

### Experiment 2

Building a Complete Machine Learning Project

Implemented using:

* Dataset Generation
* Data Preprocessing
* Data Visualization
* Model Training
* Model Evaluation
* Prediction System
* GUI Application

---

## Future Enhancements

* Integration with real student datasets
* Grade prediction instead of Pass/Fail prediction
* Web-based interface using Flask
* Performance analytics dashboard
* Database integration
* Student report generation
* Cloud deployment

---

## Author

Dharamraj Singh

Master of Computer Applications (MCA)

Galgotias University
