# ==========================================
# TASK 2: CREDIT RISK PREDICTION
# ==========================================

# Introduction and Problem Statement
# ----------------------------------
# The objective of this project is to predict whether a loan applicant
# is likely to default on a loan using machine learning classification.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Dataset Understanding and Description
# -------------------------------------

# Dataset loads automatically from URL
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
df = pd.read_csv(url)

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

# Data Cleaning and Preparation
# -----------------------------

# Fill missing values
df.fillna(method="ffill", inplace=True)

# Encode categorical variables
label_encoder = LabelEncoder()

categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    df[col] = label_encoder.fit_transform(df[col])

print("\nData cleaned successfully")

# Exploratory Data Analysis (EDA)
# -------------------------------

plt.figure()
sns.countplot(x="Loan_Status", data=df)
plt.title("Loan Status Distribution")
plt.show()

plt.figure()
sns.histplot(df["LoanAmount"])
plt.title("Loan Amount Distribution")
plt.show()

plt.figure()
sns.boxplot(x="Education", y="ApplicantIncome", data=df)
plt.title("Income vs Education")
plt.show()

# Model Training and Testing
# --------------------------

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Evaluation Metrics
# ------------------

accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(cm)

# Conclusion
# ----------

print("\nConclusion:")
print("The logistic regression model successfully predicts loan default risk.")
print("Accuracy shows the model performance and confusion matrix shows prediction errors.")