from re import X
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,test_size=0.20,random_state=42 # type: ignore
)

iso_model = IsolationForest(
    n_estimators=200,contamination='auto',
    random_state=42
)
iso_model.fit(X_train)

y_pred = iso_model.predict(X_test)
y_pred = [1 if x == -1 else 0 for x in y_pred]

accuracy = accuracy_score(y_test, y_pred)
print("\n========== Isolation Forest ==========")
print("Accuracy :", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

joblib.dump(iso_model, "iso_model.pkl")

print("\nIsolation Forest model saved as iso_model.pkl")