import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("ford_car_dataset.csv")

# Prepare features and target
X = df.drop("price", axis=1)
y = df["price"]

# One-hot encoding
X = pd.get_dummies(X, drop_first=True)
encoded_columns = X.columns.tolist()

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Save files
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/LR_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoded_columns, "models/columns.pkl")

print("Model saved successfully!")