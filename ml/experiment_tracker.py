import mlflow
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import pandas as pd


mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("alphahack_learn_rate_and_depth_experiment")


df = pd.read_csv("data/featured.csv")
df = df.sort_values("year").reset_index(drop=True)

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, shuffle=False
)

cat_features = [
    "business_type",
    "is_rev_line_of_loan",
    "is_franchise",
    "industry_sector",
    "okved_risk_level",
    "has_tax_arrears",
    "has_blocked_accounts",
    "loan_purpose",
    "ownership_structure",
    "business_scale",
]


grid = [(lr, depth) for lr in [0.01, 0.015, 0.02] for depth in [4, 6, 8]]

with mlflow.start_run(run_name="catboost_lr_depth_grid"):
    for num, (lr, depth) in enumerate(grid, start=1):
        print(
            f"\n\n\n ----------------------------------> model {num}/{len(grid)} (lr={lr}, depth={depth}) <---------------------------------------"
        )

        with mlflow.start_run(run_name=f"lr_{lr}_depth_{depth}", nested=True):
            model = CatBoostClassifier(
                iterations=3000,
                learning_rate=lr,
                depth=depth,
                loss_function="Logloss",
                auto_class_weights="Balanced",
                task_type="GPU",
                random_seed=42,
                verbose=100,
            )

            model.fit(
                X_train,
                y_train,
                cat_features=cat_features,
                eval_set=(X_val, y_val),
                use_best_model=True,
                early_stopping_rounds=100,
            )

            y_pred = model.predict(X_val)
            accuracy = accuracy_score(y_val, y_pred)
            recall = recall_score(y_val, y_pred, pos_label=0)
            f1 = f1_score(y_val, y_pred, pos_label=0)

            mlflow.log_params(
                {
                    "learning_rate": lr,
                    "depth": depth,
                    "iterations": 1100,
                    "best_iteration": model.get_best_iteration(),
                }
            )
            mlflow.log_metrics(
                {
                    "accuracy": float(accuracy),
                    "recall_class_0": float(recall),
                    "f1_class_0": float(f1),
                }
            )
