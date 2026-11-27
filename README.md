
# Student Performance Prediction Using Machine Learning

## Project Overview
This project aims to predict students' exam scores using Machine Learning techniques based on factors such as study hours, attendance, previous scores, tutoring sessions and other student-related attributes.

## Dataset
The dataset used in this project is the Student Performance Factors dataset, containing information about various factors that may influence student academic performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Data Preprocessing
- Checked missing values.
- Handled missing values using mode imputation.
- Checked duplicate records.
- Converted categorical variables into numerical format using One-Hot Encoding.
- Applied StandardScaler for feature scaling.

## Machine Learning Models
The following models were trained and evaluated:
- Linear Regression
- Ridge Regression
- Support Vector Regression (SVR)

## Model Evaluation
The models were evaluated using:
- Mean Squared Error (MSE)
- R-squared (R²) Score

### Results

| Model | MSE | R² Score |
|---|---:|---:|
| Linear Regression | 3.256020 | 0.769650 |
| Ridge Regression | 3.255949 | 0.769655 |
| SVR | 3.380340 | 0.760854 |

Ridge Regression achieved the best performance in this experiment, although its results were very close to Linear Regression.

## Visualizations
- Correlation Heatmap
- Model Comparison using R² Score
- Model Comparison using MSE
- Actual vs Predicted Exam Scores

## Conclusion
This project demonstrates how Machine Learning can be used to predict student exam scores based on academic, personal and environmental factors. Among the models tested, Ridge Regression achieved the highest R² score.

## Author
BCA Student | Machine Learning Project
