import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"

data = pd.read_csv(url)
print("First 5 rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns)

print("\nDataset information:")
print(data.info())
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


print("\nZero values in important columns:")

cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in cols:
    print(col, ":", (data[col] == 0).sum())




# Diabetes outcome distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=data, x="Outcome")

plt.title("Diabetes Outcome Distribution")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Number of People")

plt.show()

plt.figure(figsize=(7, 5))

sns.histplot(
    data=data,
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
    data=data,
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

correlation = data.corr()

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
    data=data,
    x="Outcome",
    y="Age"
)

plt.title("Age Distribution by Diabetes Outcome")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Age")

plt.show()



# Replace invalid zeros with NaN

cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

data[cols] = data[cols].replace(0, float("nan"))

print("\nMissing values after replacing zeros:")
print(data.isnull().sum())

# Fill missing values using median

for col in cols:
    data[col] = data[col].fillna(data[col].median())

print("\nMissing values after cleaning:")
print(data.isnull().sum())

print("\nCleaned dataset shape:")
print(data.shape)

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate rows:")
print(data.duplicated().sum())

print("\nUpdated statistics:")
print(data.describe())


data.to_csv("diabetes_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Separate features and target

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)



from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("First 10 predictions:")
print(predictions[:10])

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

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



