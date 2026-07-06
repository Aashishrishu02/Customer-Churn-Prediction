# Loopwise: Customer Churn Prediction & Analytics Platform

Loopwise is a production-ready, industry-grade customer churn prediction and portfolio analytics dashboard. Deployed as a modern Streamlit application powered by machine learning (Scikit-Learn, Gradient Boosting), it enables customer success teams and executives to inspect customer statistics, explore churn drivers, perform real-time churn predictions, run batch uploads, and evaluate model performance metrics in an elegant, responsive user interface.

## 📋 Problem Statement

Acquiring new customers is 5 to 25 times more expensive than retaining existing ones. In subscription-based business models, reducing customer churn by even 5% can increase profits by 25% to 95%. 

**Loopwise** solves this problem by:
1. Identifying high-risk customers based on behavioral characteristics (tenure, support calls, payment delays, activity, usage frequency).
2. Providing explainable churn risk factors to help customer success managers take preventative measures.
3. Supplying an interactive data analysis layer for exploring churn trends across subscription levels and contracts.

---

## 📊 Dataset Overview

The project uses a customer portfolio database containing **440,832 records** and 12 baseline dimensions:

| Column Name | Data Type | Description |
|---|---|---|
| `CustomerID` | Numeric | Unique customer identifier (dropped during training) |
| `Age` | Numeric | Customer age (18 - 90) |
| `Gender` | Categorical | Male or Female |
| `Tenure` | Numeric | Length of customer relationship in months |
| `Usage Frequency` | Numeric | Frequency of service usage per month (days active) |
| `Support Calls` | Numeric | Number of support calls registered by the customer |
| `Payment Delay` | Numeric | Number of days payment is delayed |
| `Subscription Type` | Categorical | Tier level: Basic, Standard, Premium |
| `Contract Length` | Categorical | Terms of plan: Monthly, Quarterly, Annual |
| `Total Spend` | Numeric | Cumulative spend of customer in USD |
| `Last Interaction` | Numeric | Days since last user activity |
| `Churn` | Binary (Target) | 1 if customer churned, 0 otherwise |

---

## 🛠️ Technologies Used

- **Core Logic & Pipelines**: Python 3.14, Pandas, NumPy
- **Machine Learning**: Scikit-Learn (Logistic Regression, Decision Trees, Random Forests, KNN, Naive Bayes, Gradient Boosting)
- **Deployment**: Streamlit
- **Data Visualizations**: Plotly (interactive charts), Seaborn, Matplotlib
- **Serialization**: Joblib

---

## 🤖 Machine Learning Pipeline

```
Raw Data -> Missing Imputation -> Ordinal Encoding -> Standard Scaling -> Train/Test Split -> Multi-Model Train -> Selection -> Serialization
```

1. **Preprocessing & Cleaning**:
   - Dropped ID column (`CustomerID`).
   - Imputed numerical variables using column-wise **medians**.
   - Imputed categorical variables using column-wise **modes**.
   - Evaluated outliers using the **IQR method**.
   - Encoded categorical variables using ordinal mappings:
     - `Gender`: `{'Female': 0, 'Male': 1}`
     - `Subscription Type`: `{'Basic': 0, 'Standard': 1, 'Premium': 2}`
     - `Contract Length`: `{'Monthly': 0, 'Quarterly': 1, 'Annual': 2}`
   - Scaled numerical features using a `StandardScaler`.
2. **Train-Test Split**: Stratified 80/20 train-test split to maintain class balance across training and validation splits.
3. **Model Selection**: Trained and compared six models. The best classifier was automatically selected based on a balanced metric: **0.5 * F1 Score + 0.5 * ROC AUC**.
4. **Active Classifier**: **Gradient Boosting Classifier** outperformed other models (F1 Score: ~1.00, ROC AUC: ~1.00), demonstrating exceptional classification boundaries on this dataset.

---

## 📈 Model Performance Dashboard

Our validation results show the following model comparison metrics:

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** | **99.99%** | **99.99%** | **100.00%** | **100.00%** | **100.00%** |
| **Decision Tree** | 99.73% | 100.00% | 99.52% | 99.76% | 99.94% |
| **Random Forest** | 99.72% | 99.99% | 99.50% | 99.75% | 100.00% |
| **Naive Bayes** | 93.29% | 96.25% | 91.73% | 93.94% | 98.08% |
| **KNN** | 91.80% | 99.96% | 85.66% | 92.26% | 98.71% |
| **Logistic Regression** | 87.01% | 89.54% | 87.29% | 88.40% | 94.43% |

---

## 💎 Features

- **🏠 Home Page**: Summary executive statistics (Total Customers, Churn rate, Average Tenure/Spend) styled as glassmorphic widgets.
- **📊 Data Explorer**: Search by ID, slide age boundaries, and filter by categorical groups. Complete CSV export support.
- **📈 Visualizations Page**: Beautiful interactive Plotly charts showing churn distributions, categorical breakdowns, boxplots, histograms, and correlation heatmaps.
- **🤖 Prediction Page**:
  - **Single Prediction**: Enter a profile and receive color-coded risk indicators (Red/Green), confidence probabilities, warning flags, and gauge indicators.
  - **Batch Prediction**: Upload a custom CSV, predict churn outcomes, and download the annotated outputs.
  - **History Logs**: Real-time logging of prediction records for export.
- **📉 Model Performance**: Compare classifiers, inspect the confusion matrix, and view ROC curves.
- **ℹ About Page**: Platform architecture details.

---

## 📂 Project Structure

```
Customer-Churn-Prediction/
│
├── venv/                       # Python Virtual Environment
├── notebook.ipynb             # Jupyter Notebook for EDA & Analysis
├── app.py                      # Streamlit Multi-Page Web App
├── train_model.py              # Modular ML Training Pipeline
├── best_model.pkl              # Saved Best Model (Root-level)
├── scaler.pkl                  # Saved Preprocessing Scaler (Root-level)
├── customer_data.csv           # Working Dataset (Cleaned)
├── requirements.txt            # Project Dependencies
├── README.md                   # Project Documentation
│
├── screenshots/                # Application Screenshots
│      ├── home.png
│      ├── data_explorer.png
│      ├── visualizations.png
│      ├── prediction.png
│      ├── performance.png
│      └── about.png
│
├── assets/                     # Graphic Assets
│      ├── logo.png
│      └── background.png
│
├── models/                     # Serialized Model Artifacts
│      ├── best_model.pkl
│      ├── scaler.pkl
│      ├── features.pkl
│      ├── model_comparison.csv
│      ├── feature_importance.csv
│      ├── best_model_cm.pkl
│      ├── best_model_roc.pkl
│      └── best_model_report.pkl
│
└── utils.py                    # Preprocessing & Visualization Utility Helpers
```

---

## 📸 Screenshots

Here are previews of the interactive dashboard pages:

### 🏠 Landing Dashboard
![Home Page](./screenshots/home.png)

### 📊 Portfolio Data Explorer
![Data Explorer](./screenshots/data_explorer.png)

### 📈 Interactive Charts & Correlations
![Visualizations](./screenshots/visualizations.png)

### 🔮 Real-Time Customer Prediction (High Risk Example)
![Predictions Page](./screenshots/prediction.png)

### 📉 Classifier Validation Diagnostics
![Performance Page](./screenshots/performance.png)

---

## ⚙️ Installation & Usage

### Prerequisites
- Python 3.10 - 3.14
- pip (package manager)

### Step 1: Clone and Set Up environment
Navigate to the directory and run:
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Train the Models
Train the classifiers, create the comparison CSV, and serialize the best model:
```bash
python train_model.py
```

### Step 3: Run the Streamlit Dashboard
Launch the web interface locally:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your web browser.

---

## 🔮 Future Improvements

- **SHAP Integration**: Add localized SHAP/LIME visualization blocks on the prediction page.
- **Auto-Retrain Cron**: Trigger model retraining when new batch data uploads occur.
- **Email Alerts**: Hook Webhooks to email/slack notification channels when high-risk profiles are flagged.

---

## 👥 Author
**Loopwise Dev Team**  
*Built with Antigravity AI, a pairing assistant by Google DeepMind.*

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
