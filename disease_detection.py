
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

# ---------------------------------
# 1. Load Dataset
# ---------------------------------

df = pd.read_csv("dataset/disease_dataset.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# ---------------------------------
# 2. Clean Column Names
# ---------------------------------

df.columns = df.columns.str.strip()

# Find disease column
disease_col = next(
    (c for c in df.columns if c.lower().strip() == "disease"),
    None
)

if disease_col is None:
    raise ValueError("Dataset must contain a Disease column.")

# Find symptom columns
symptom_cols = [
    c for c in df.columns
    if c.lower().strip().replace(" ", "_").startswith("symptom")
]

if not symptom_cols:
    raise ValueError("No Symptom columns found in dataset.")

# ---------------------------------
# 3. Clean Symptom Data
# ---------------------------------

def clean_symptom(value):
    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    if value in ["", "nan", "none"]:
        return None

    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value)
    value = value.strip("_")

    return value


def extract_symptoms(row):
    symptoms = [
        clean_symptom(row[col])
        for col in symptom_cols
    ]

    return sorted(set(s for s in symptoms if s))


df[disease_col] = df[disease_col].astype(str).str.strip()
df["symptoms"] = df.apply(extract_symptoms, axis=1)

# Remove rows without disease or symptoms
df = df[
    (df[disease_col] != "") &
    (df["symptoms"].map(len) > 0)
].copy()

# Remove classes with fewer than 2 examples
counts = df[disease_col].value_counts()
df = df[df[disease_col].isin(counts[counts >= 2].index)]

if df[disease_col].nunique() < 2:
    raise ValueError("At least two disease classes are required.")

print("\nCleaned Dataset:")
print(df[[disease_col, "symptoms"]].head())

# ---------------------------------
# 4. Prepare Features and Labels
# ---------------------------------

X_train_sym, X_test_sym, y_train, y_test = train_test_split(
    df["symptoms"],
    df[disease_col],
    test_size=0.20,
    random_state=42,
    stratify=df[disease_col]
)

# Convert symptoms into numerical values
mlb = MultiLabelBinarizer()

X_train = mlb.fit_transform(X_train_sym)
X_test = mlb.transform(X_test_sym)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Total Symptoms:", len(mlb.classes_))

# ---------------------------------
# 5. Train Machine Learning Model
# ---------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# ---------------------------------
# 6. Evaluate Model
# ---------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# ---------------------------------
# 7. Confusion Matrix
# ---------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

plt.figure(figsize=(14, 12))

sns.heatmap(
    cm,
    cmap="Blues",
    annot=False,
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Disease Prediction - Confusion Matrix")
plt.xlabel("Predicted Disease")
plt.ylabel("Actual Disease")
plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# ---------------------------------
# 8. Feature Importance Graph
# ---------------------------------

importance = model.feature_importances_

feature_df = pd.DataFrame({
    "Symptom": mlb.classes_,
    "Importance": importance
})

feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
).head(15)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_df,
    x="Importance",
    y="Symptom"
)

plt.title("Top 15 Important Symptoms")
plt.tight_layout()

plt.savefig("feature_importance.png", dpi=300)
plt.show()

# ---------------------------------
# 9. Save Trained Model
# ---------------------------------

joblib.dump(
    {
        "model": model,
        "mlb": mlb
    },
    "disease_model.pkl"
)

print("\nModel Saved Successfully!")

# ---------------------------------
# 10. Predict Disease from Symptoms
# ---------------------------------

print("\n================================")
print("      DISEASE PREDICTION")
print("================================")

print("\nAvailable Symptoms:")
print(", ".join(mlb.classes_))

user_input = input(
    "\nEnter symptoms separated by commas: "
)

user_symptoms = [
    clean_symptom(s)
    for s in user_input.split(",")
]

user_symptoms = sorted(
    set(s for s in user_symptoms if s)
)

known_symptoms = set(mlb.classes_)

unknown = [
    s for s in user_symptoms
    if s not in known_symptoms
]

valid_symptoms = [
    s for s in user_symptoms
    if s in known_symptoms
]

if unknown:
    print("\nUnknown symptoms:", ", ".join(unknown))

if not valid_symptoms:
    print("\nPlease enter at least one valid symptom.")
else:
    input_data = mlb.transform([valid_symptoms])

    prediction = model.predict(input_data)[0]

    print("\n--------------------------------")
    print("Predicted Disease:", prediction)
    print("--------------------------------")

    print(
        "\nNote: This is an experimental "
        "machine learning prediction, "
        "not a medical diagnosis."
    )
