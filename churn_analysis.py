import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
import shap

# Load dataset (update filename if needed)
df = pd.read_csv("customer_churn.csv")

# Inspect the dataset
print("Shape:", df.shape)
print("Columns:", df.columns)
print(df.head())
print(df['churn'].value_counts())  # Adjust column name if it's 'Churn'


df['has_multiple_devices'] = df['has_multiple_devices'].map({'Yes': 1, 'No': 0})
df['is_premium_plan'] = df['is_premium_plan'].map({'Yes': 1, 'No': 0})

print(df.isnull().sum())

df = df.fillna(0)

df = df.drop_duplicates()

target = "churn"   # adjust if column name is lowercase 'churn'
feature_cols = [c for c in df.columns if c != target]

X = df[feature_cols]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)


model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

print("\nXGBoost Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_xgb))

print("\nXGBoost Classification Report:")
print(classification_report(y_test, y_pred_xgb))

print("\nXGBoost ROC-AUC Score:", roc_auc_score(y_test, y_prob_xgb))

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test)

shap.initjs()
shap.force_plot(explainer.expected_value, shap_values[0,:], X_test.iloc[0,:])

shap_df = pd.DataFrame(shap_values, columns=X_test.columns)
shap_df["customer_index"] = X_test.index
shap_df["churn_probability"] = y_prob_xgb
shap_df["predicted_churn"] = y_pred_xgb

shap_df.to_csv("shap_feature_importance.csv", index=False)
print("\nSaved shap_feature_importance.csv for Power BI.")

#-----
results_df = X_test.copy()
results_df["actual_churn"] = y_test.values
results_df["predicted_churn"] = y_pred_xgb
results_df["churn_probability"] = y_prob_xgb


results_df.to_csv("churn_predictions.csv", index=False)
print("\nSaved churn_predictions.csv for Power BI dashboard.")
