import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
import joblib

data = pd.read_csv("healthcare.csv")

X = data.drop("outcome", axis=1)
y = data["outcome"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression()
model.fit(X_scaled, y)

joblib.dump(model, "healthcare_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler created")
