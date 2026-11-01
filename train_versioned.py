import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pathlib import Path

data = pd.read_csv("data/iris.csv")

X = data.drop(columns=["species"])
y = data["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/iris_model.joblib")

print("Dataset rows:", len(data))
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print(f"Accuracy: {accuracy:.4f}")
print("Model saved to models/iris_model.joblib")
