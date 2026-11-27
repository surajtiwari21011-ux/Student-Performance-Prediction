import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
data = pd.read_csv("StudentPerformanceFactors (1).csv")

# Display first 5 rows
print(data.head())

# Dataset Inspection

print("\nDataset Shape:", data.shape)

print("\nDataset Information:")
data.info()

print("\nStatistical Summary:")
print(data.describe())

print("\nColumn Names:")
print(data.columns.tolist())


# Check and remove duplicates

print("\nDuplicate Rows:", data.duplicated().sum())

data = data.drop_duplicates()

print("Shape After Removing Duplicates:", data.shape)

# Check Missing Values

print("\nMissing Values:")
print(data.isnull().sum())

# Handle Missing Values

categorical_columns = [
    "Teacher_Quality",
    "Parental_Education_Level",
    "Distance_from_Home"
]

for column in categorical_columns:
    data[column] = data[column].fillna(data[column].mode()[0])

print("\nMissing Values After Cleaning:")
print(data.isnull().sum())

# Categorical Encoding

data_encoded = pd.get_dummies(data, drop_first=True)

print("\nEncoded Dataset:")
print(data_encoded.head())

print("\nEncoded Dataset Shape:", data_encoded.shape)

# Correlation Analysis

correlation = data_encoded.corr()

print("\nCorrelation with Exam Score:")
print(correlation["Exam_Score"].sort_values(ascending=False))

# Create Heatmap
plt.figure(figsize=(16, 12))

sns.heatmap(correlation, cmap="coolwarm", annot=False)

plt.title("Correlation Heatmap - Student Performance")
plt.tight_layout()

plt.savefig("correlation_heatmap.png", dpi=300)

plt.show()

# Separate Features and Target

X = data_encoded.drop("Exam_Score", axis=1)
y = data_encoded["Exam_Score"]

# Split the Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Apply Standard Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "SVR": SVR()
}

results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MSE": mse,
        "R2 Score": r2
    }

    print(f"\n{name}")
    print("MSE:", mse)
    print("R2 Score:", r2)


# Model Comparison

comparison = pd.DataFrame(results).T

print("\nModel Comparison:")
print(comparison)

# R2 Score Comparison Graph

plt.figure(figsize=(8, 5))

comparison["R2 Score"].plot(kind="bar")

plt.title("Model Comparison - R2 Score")
plt.ylabel("R2 Score")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("model_comparison_r2.png", dpi=300)
plt.show()


# MSE Comparison Graph

plt.figure(figsize=(8, 5))

comparison["MSE"].plot(kind="bar")

plt.title("Model Comparison - Mean Squared Error")
plt.ylabel("MSE")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("model_comparison_mse.png", dpi=300)
plt.show()

# Best Model Selection

best_model_name = max(results, key=lambda name: results[name]["R2 Score"])

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)
print("Best R2 Score:", results[best_model_name]["R2 Score"])
print("Best MSE:", results[best_model_name]["MSE"])


# Final Predictions

final_predictions = best_model.predict(X_test_scaled[:5])

print("\nActual vs Predicted Exam Scores:")

for actual, predicted in zip(y_test.iloc[:5], final_predictions):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")


# Actual vs Predicted Graph

plt.figure(figsize=(8, 5))

plt.scatter(y_test[:5], final_predictions)

plt.xlabel("Actual Exam Scores")
plt.ylabel("Predicted Exam Scores")
plt.title("Actual vs Predicted Exam Scores")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
plt.show()