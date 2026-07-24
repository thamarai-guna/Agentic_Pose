import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier


RANDOM_STATE = 42
FEATURES = [
    "knee_angle",
    "hip_angle",
    "spine_angle",
    "shoulder_angle",
    "elbow_angle",
]


def prepare_data(path="final_dataset.csv"):
    df = pd.read_csv(path)
    print(df.head())
    print(df.shape)

    df["error_type"] = df["error_type"].replace("none", "correct")
    df = df.dropna().drop_duplicates()

    # Binary target: 0 = correct, 1 = incorrect
    df["target"] = (df["error_type"] != "correct").astype(int)

    X = df[FEATURES]
    y = df["target"]

    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    print("\n🔍 {}".format(name))
    print("Accuracy :", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall   :", metrics["recall"])
    print("F1-score :", metrics["f1"])
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    return metrics, y_pred


def main():
    X_train, X_test, y_train, y_test = prepare_data()

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=800,
            max_depth=None,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=800,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        ),
        "SVM": SVC(
            C=4.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
        ),
    }

    all_results = []
    best_name = None
    best_model = None
    best_pred = None
    best_acc = -1.0

    for name, model in models.items():
        metrics, y_pred = evaluate(name, model, X_train, X_test, y_train, y_test)
        all_results.append((name, metrics))

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_name = name
            best_model = model
            best_pred = y_pred

    print("\n===== Summary =====")
    for name, metrics in all_results:
        print(
            "{} -> Accuracy: {:.4f}, Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}".format(
                name,
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
            )
        )

    cm = confusion_matrix(y_test, best_pred)
    print("\nBest model:", best_name)
    print("Confusion Matrix:\n", cm)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - {}".format(best_name))
    plt.tight_layout()
    plt.show()

    joblib.dump(best_model, "posture_model.pkl")
    print("✅ Model saved as posture_model.pkl ({})".format(best_name))


if __name__ == "__main__":
    main()