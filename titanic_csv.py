import numpy as np
import pandas as pd
from helpers import train_test_split


class Multipassmodel:
    def __init__(self, alpha=0.5, iterations=2000):
        self.alpha = alpha
        self.iterations = iterations
        self.w = None
        self.b = 0

    def predict_prob(self, x):
        z = x @ self.w + self.b
        return 1 / (1 + np.exp(-z))

    def fit(self, x_train, y_train):
        n = len(x_train)
        self.w = np.zeros(x_train.shape[1])

        for i in range(self.iterations):
            p = self.predict_prob(x_train)
            error = p - y_train

            dw = (x_train.T @ error) / n
            db = np.sum(error) / n

            self.w = self.w - self.alpha * dw
            self.b = self.b - self.alpha * db

    def predict(self, x):
        return (self.predict_prob(x) >= 0.5).astype(int)


df = pd.read_csv("titanic.csv")
df = df[["Survived", "Pclass", "Sex", "Age", "Fare"]]
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

features = ["Pclass", "Sex", "Age", "Fare"]
x = df[features].to_numpy(dtype=float)
y = df["Survived"].to_numpy()

# 1. Split BEFORE filling blanks or scaling
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, seed=42)

# 2. Fill missing Age (column 2) using ONLY x_train's median
age_med = np.nanmedian(x_train[:, 2])
x_train[:, 2] = np.where(np.isnan(x_train[:, 2]), age_med, x_train[:, 2])
x_test[:, 2] = np.where(np.isnan(x_test[:, 2]), age_med, x_test[:, 2])

# 3. Scale using ONLY x_train's min and max
x_min = x_train.min(axis=0)
x_max = x_train.max(axis=0)
denom = x_max - x_min
safe_denom = np.where(denom == 0, 1, denom)

x_train = (x_train - x_min) / safe_denom
x_test = (x_test - x_min) / safe_denom

model = Multipassmodel(alpha=0.5, iterations=2000)
model.fit(x_train, y_train)

preds = model.predict(x_test)
accuracy = np.mean(preds == y_test)
baseline = np.mean(y_test == 0)

print("Accuracy:", accuracy)
print("Baseline:", baseline)
print("Bias:", model.b)
for name, weight in zip(features, model.w):
    print(name, ":", weight)