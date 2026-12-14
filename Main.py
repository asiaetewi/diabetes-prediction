
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# Load the dataset

url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"

data = pd.read_csv(url)

print("First 5 rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns)

print("\nDataset information:")
data.info()

print("\nBasic statistics:")
print(data.describe())

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate rows:")
print(data.duplicated().sum())

print("\nData types:")
print(data.dtypes)

print("\nTarget distribution:")
print(data["Outcome"].value_counts())


# Check zero values

cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

print("\nZero values in important columns:")

for col in cols:
    print(col, ":", (data[col] == 0).sum())


# Replace invalid zeros with NaN

data[cols] = data[cols].replace(0, float("nan"))

print("\nMissing values after replacing zeros:")
print(data.isnull().sum())


# Separate features and target

X = data.drop("Outcome", axis=1)
y = data["Outcome"]


# Split the data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# Fill missing values using median

imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X.columns
)

print("\nMissing values after cleaning:")
print(X_train.isnull().sum())


# Save cleaned data

cleaned_data = X.copy()

cleaned_data[cols] = cleaned_data[cols].fillna(
    pd.Series(imputer.statistics_, index=X.columns)[cols]
)

cleaned_data["Outcome"] = y

cleaned_data.to_csv("diabetes_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")


# Visualizations

plt.figure(figsize=(6, 4))

sns.countplot(data=data, x="Outcome")

plt.title("Diabetes Outcome Distribution")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Number of People")

plt.show()


plt.figure(figsize=(7, 5))

sns.histplot(
    data=cleaned_data,
    x="Glucose",
    hue="Outcome",
    kde=True,
    element="step"
)

plt.title("Glucose Levels by Diabetes Outcome")
plt.xlabel("Glucose Level")
plt.ylabel("Number of People")

plt.show()


plt.figure(figsize=(7, 5))

sns.histplot(
    data=cleaned_data,
    x="BMI",
    hue="Outcome",
    kde=True,
    element="step"
)

plt.title("BMI Distribution by Diabetes Outcome")
plt.xlabel("BMI")
plt.ylabel("Number of People")

plt.show()


plt.figure(figsize=(10, 8))

correlation = cleaned_data.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()


plt.figure(figsize=(7, 5))

sns.boxplot(
    data=cleaned_data,
    x="Outcome",
    y="Age"
)

plt.title("Age Distribution by Diabetes Outcome")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Age")

plt.show()


# Logistic Regression

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nLogistic Regression Results")

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


plt.figure(figsize=(6, 4))

sns.heatmap(
    confusion_matrix(y_test, predictions),
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()


# Decision Tree

tree = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

tree.fit(X_train, y_train)

tree_pred = tree.predict(X_test)

print("\nDecision Tree Accuracy:")
print(accuracy_score(y_test, tree_pred))


# Random Forest

forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

forest.fit(X_train, y_train)

forest_pred = forest.predict(X_test)

print("\nRandom Forest Accuracy:")
print(accuracy_score(y_test, forest_pred))


# Compare the models

models = {
    "Logistic Regression": predictions,
    "Decision Tree": tree_pred,
    "Random Forest": forest_pred
}

for name, pred in models.items():

    print("\n", name)

    print("Accuracy:", accuracy_score(y_test, pred))
    print("Precision:", precision_score(y_test, pred))
    print("Recall:", recall_score(y_test, pred))
    print("F1 Score:", f1_score(y_test, pred))


# Model accuracy comparison

names = ["Logistic Regression", "Decision Tree", "Random Forest"]

scores = [
    accuracy_score(y_test, predictions),
    accuracy_score(y_test, tree_pred),
    accuracy_score(y_test, forest_pred)
]

plt.figure(figsize=(7, 4))

plt.bar(names, scores)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.show()


# Save the Random Forest model

joblib.dump(forest, "diabetes_model.pkl")

print("\nModel saved successfully!")
