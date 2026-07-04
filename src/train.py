from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pandas as pd
import joblib

# Load Dataset
housing = fetch_california_housing()

# Create DataFrame
df = pd.DataFrame(housing.data, columns=housing.feature_names)

# Target Column
df["Price"] = housing.target

# Save Dataset
df.to_csv("dataset/housing.csv", index=False)

print("Dataset saved successfully!")

# Features and Target
X = df.drop("Price", axis=1)
y = df["Price"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# Prediction
y_pred = model.predict(X_test)

# Accuracy
score = r2_score(y_test, y_pred)

print("\nR2 Score:", round(score, 4))

# Save Model
joblib.dump(model, "models/house_price_model.pkl")

print("\nModel saved successfully!")