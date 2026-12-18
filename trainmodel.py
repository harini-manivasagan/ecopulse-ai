import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# 1. Load the 10,000 industrial sensor rows from CSV
df = pd.read_csv("ai4i2020.csv")

# 2. Physics-based Feature Engineering:
# Machines overheat when Process Temp rises far above ambient Air Temp
df["Temp_Diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
# Mechanical Power (Watts) = Torque (Nm) * Angular Velocity (rad/s)
df["Power_W"] = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2 * 3.1416 / 60)

# 3. Define Input Features (X) and Target Label (y)
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temp_Diff",
    "Power_W"
]
X = df[features]
y = df["Machine failure"]  # 0 = Healthy, 1 = Failure

# 4. Split data: 80% for training the model, 20% for testing on unseen data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Initialize & Train the Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, y_train)

# 6. Check accuracy and save the trained model file
print("--- Model Evaluation on Unseen Test Data ---")
print(classification_report(y_test, model.predict(X_test)))

joblib.dump(model, "pdm_model.pkl")
print("Success! Saved trained ML model as pdm_model.pkl")