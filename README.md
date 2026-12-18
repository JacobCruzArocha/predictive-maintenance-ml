# Predictive Maintenance System

A machine learning-based equipment failure detection application built with Python, Scikit-learn, Random Forest, 
and Streamlit.

Developed by Jacob Cruz Arocha as a personal portfolio project demonstrating applied artificial intelligence,
software engineering, and quality assurance.

## Project Overview

This application analyzes industrial equipment sensor measurements to classify operating conditions as normal
or potential failure.

## Live Application

[Launch Predictive Maintenance System](https://jacob-predictive-maintenance.streamlit.app)

## Technologies

- Python 3.12.10
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Joblib
- Pytest
- Git and GitHub
- PyCharm

## Dataset

AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

- 10,000 synthetic industrial records
- 14 original columns
- 6 selected input features
- 339 machine failures
- 9,661 non-failure records

Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Machine Learning Implementation

- Feature selection and data leakage prevention
- Stratified 80/20 train-test split
- One-hot encoding
- Random Forest with 200 estimators
- Balanced class weighting
- Scikit-learn preprocessing pipeline
- Model serialization using Joblib

## Model Performance

| Metric | Result |
|---|---:|
| Overall accuracy | 97.95% |
| Balanced accuracy | 82.62% |
| Failure precision | 71% |
| Failure recall | 66% |
| Failure F1-score | 69% |

Confusion matrix:

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1914 | 18 |
| Actual Failure | 23 | 45 |

## Software Quality Assurance

Six automated tests executed successfully using Pytest:

- Dataset dimensions
- Missing value validation
- Train-test split validation
- Normal operation prediction
- Failure prediction
- Prediction probability range

Test execution result: 6/6 passed.

## Installation and Usage

1. Clone this repository.
2. Create and activate a Python 3.12 virtual environment.
3. Install dependencies with `python -m pip install -r requirements.txt`.
4. Download and extract the UCI dataset into `data/ai4i2020.csv`.
5. Train the model with `python train_model.py`.
6. Run automated tests with `python -m pytest -v`.
7. Launch the dashboard with `python -m streamlit run app.py`.

## Limitations and Future Improvements

- The dataset is synthetic.
- The model missed 23 failures in the held-out test set.
- Model scores are not calibrated failure probabilities.
- Future improvements include hyperparameter optimization, improved failure recall, expanded test coverage and CI/CD integration.
- This application is an educational prototype and is not intended for operational safety or maintenance decisions.

## Author

Jacob Cruz Arocha

- Computer Science, Western Governors University
- Autonomous Vehicle Testing and Validation Professional
- United States Marine Corps Veteran

LinkedIn: https://www.linkedin.com/in/jacob-arocha-b24406147

## License

Original project code is licensed under the MIT License. The UCI dataset is subject to its own licensing and attribution requirements.
