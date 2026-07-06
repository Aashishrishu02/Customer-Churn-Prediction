import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except (ImportError, Exception):
    XGBOOST_AVAILABLE = False

# Import helper functions
from utils import load_raw_data, preprocess_pipeline, FEATURES, NUMERICAL_COLS, TARGET

def detect_outliers_iqr(df):
    """Detects and prints summary of outliers using IQR method for numerical columns."""
    print("\n" + "="*50)
    print("OUTLIER DETECTION (IQR METHOD)")
    print("="*50)
    outlier_info = {}
    for col in NUMERICAL_COLS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outlier_pct = len(outliers) / len(df) * 100
        outlier_info[col] = {
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'count': len(outliers),
            'percentage': outlier_pct
        }
        print(f"Feature '{col}': Bounds [{lower_bound:.2f}, {upper_bound:.2f}] | Outliers: {len(outliers)} ({outlier_pct:.2f}%)")
    return outlier_info

def main():
    print("Starting Model Training Pipeline...")
    
    # 1. Load data
    print("\n1. Loading Raw Dataset...")
    df_raw = load_raw_data('customer_data.csv')
    print(f"Successfully loaded dataset with shape: {df_raw.shape}")
    
    # 2. Preprocess, impute and encode
    print("\n2. Preprocessing Data...")
    # Report duplicates
    dup_count = df_raw.drop(columns=['CustomerID'], errors='ignore').duplicated().sum()
    print(f"Duplicates found (excluding CustomerID): {dup_count}")
    
    # Detect outliers
    detect_outliers_iqr(df_raw)
    
    # Run preprocessing (imputing, ordinal encoding, and standard scaling)
    print("\nScaling features and running preprocessing pipeline...")
    X, y, scaler = preprocess_pipeline(df_raw, is_training=True)
    print(f"Features matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    # 3. Train-Test Split (stratified)
    print("\n3. Splitting into Train and Test sets (80/20, Stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")
    
    # Since KNN can be slow to predict on huge datasets, we will optimize KNN
    # or sample the KNN evaluation if needed. However, KNN with n_neighbors=5 on 88k test size
    # can take 1-2 minutes. We will train it on training set and evaluate.
    # To speed up KNN, we can use leaf_size=30 or a subset for KNN if needed.
    # Let's use the full set but print a notice.
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        'Naive Bayes': GaussianNB(),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    }
    
    if XGBOOST_AVAILABLE:
        try:
            # Test if libraries are loaded properly (dlopen issues on Mac OS)
            test_model = xgb.XGBClassifier()
            models['XGBoost'] = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, n_jobs=-1, random_state=42, eval_metric='logloss')
            print("XGBoost is available and will be trained.")
        except Exception as e:
            print(f"XGBoost is installed but failed to load system C libraries (e.g. libomp). Error: {e}")
            print("XGBoost will be excluded from training.")
    
    results = []
    trained_models = {}
    
    print("\n4. Training and Evaluating Models...")
    print("="*80)
    
    for name, model in models.items():
        print(f"Training {name}...")
        
        # Subsample for KNN to prevent execution hang on large dataset
        if name == 'KNN':
            X_train_knn = X_train.sample(n=20000, random_state=42) if len(X_train) > 20000 else X_train
            y_train_knn = y_train.loc[X_train_knn.index]
            model.fit(X_train_knn, y_train_knn)
            trained_models[name] = model
            
            X_test_knn = X_test.sample(n=5000, random_state=42) if len(X_test) > 5000 else X_test
            y_test_knn = y_test.loc[X_test_knn.index]
            y_pred = model.predict(X_test_knn)
            y_prob = model.predict_proba(X_test_knn)[:, 1]
            y_test_eval = y_test_knn
        else:
            model.fit(X_train, y_train)
            trained_models[name] = model
            
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
            y_test_eval = y_test
            
        # Calculate metrics
        acc = accuracy_score(y_test_eval, y_pred)
        prec = precision_score(y_test_eval, y_pred, zero_division=0)
        rec = recall_score(y_test_eval, y_pred, zero_division=0)
        f1 = f1_score(y_test_eval, y_pred, zero_division=0)
        auc = roc_auc_score(y_test_eval, y_prob)
        
        print(f"[{name}] Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'ROC AUC': auc
        })
        
    print("="*80)
    
    # 5. Compare Models and Select Best
    df_results = pd.DataFrame(results)
    print("\n5. Model Comparison Summary Table:")
    print(df_results.to_string(index=False))
    
    # Save comparison to CSV for Streamlit use
    df_results.to_csv('models/model_comparison.csv', index=False)
    
    # Metric for selecting best: average of F1 Score and ROC AUC
    df_results['Selection_Metric'] = 0.5 * df_results['F1 Score'] + 0.5 * df_results['ROC AUC']
    best_row = df_results.loc[df_results['Selection_Metric'].idxmax()]
    best_name = best_row['Model']
    print(f"\nBest Model Selected: {best_name} (Combined F1 & AUC: {best_row['Selection_Metric']:.4f})")
    
    best_model = trained_models[best_name]
    
    # Save best model
    print("\n6. Saving Best Model...")
    os.makedirs('models', exist_ok=True)
    
    # Save best model to models/best_model.pkl
    joblib.dump(best_model, 'models/best_model.pkl')
    # Save best model to root folder to satisfy the root level requirements
    joblib.dump(best_model, 'best_model.pkl')
    print("Successfully saved best model to 'best_model.pkl' and 'models/best_model.pkl'.")
    
    # Save features list
    joblib.dump(FEATURES, 'models/features.pkl')
    
    # Save confusion matrix data and classification report of the best model for Streamlit UI
    y_pred_best = best_model.predict(X_test)
    y_prob_best = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else y_pred_best
    
    report_dict = classification_report(y_test, y_pred_best, output_dict=True)
    joblib.dump(report_dict, 'models/best_model_report.pkl')
    
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred_best)
    joblib.dump(cm, 'models/best_model_cm.pkl')
    
    # Save ROC curve points for plotting in Streamlit
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob_best)
    # Save a subset of points (e.g. every 100th point) if too large
    step = max(1, len(fpr) // 500)
    roc_points = {'fpr': fpr[::step].tolist(), 'tpr': tpr[::step].tolist()}
    joblib.dump(roc_points, 'models/best_model_roc.pkl')
    
    # Calculate feature importances
    print("\n7. Extracting Feature Importance...")
    feature_importance = None
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = best_model.feature_importances_
    elif hasattr(best_model, 'coef_'):
        feature_importance = np.abs(best_model.coef_[0])
    
    if feature_importance is not None:
        fi_df = pd.DataFrame({
            'Feature': FEATURES,
            'Importance': feature_importance
        }).sort_values(by='Importance', ascending=False)
        fi_df.to_csv('models/feature_importance.csv', index=False)
        print("Feature importance exported successfully.")
    
    print("\nModel Training pipeline completed successfully!")

if __name__ == '__main__':
    main()
