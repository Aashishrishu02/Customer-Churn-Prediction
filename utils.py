import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Mappings for categorical variables
GENDER_MAP = {'Female': 0, 'Male': 1}
SUBSCRIPTION_MAP = {'Basic': 0, 'Standard': 1, 'Premium': 2}
CONTRACT_MAP = {'Monthly': 0, 'Quarterly': 1, 'Annual': 2}

# Inverse mappings for display/reconstruction
REV_GENDER_MAP = {v: k for k, v in GENDER_MAP.items()}
REV_SUBSCRIPTION_MAP = {v: k for k, v in SUBSCRIPTION_MAP.items()}
REV_CONTRACT_MAP = {v: k for k, v in CONTRACT_MAP.items()}

# Feature lists
NUMERICAL_COLS = [
    'Age', 'Tenure', 'Usage Frequency', 'Support Calls', 
    'Payment Delay', 'Total Spend', 'Last Interaction'
]
CATEGORICAL_COLS = ['Gender', 'Subscription Type', 'Contract Length']
FEATURES = NUMERICAL_COLS + CATEGORICAL_COLS
TARGET = 'Churn'

def load_raw_data(filepath='customer_data.csv'):
    """Loads the customer dataset, handles missing values, and returns it."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at {filepath}")
    
    df = pd.read_csv(filepath)
    # Strip column names
    df.columns = df.columns.str.strip()
    
    # Drop rows where Churn is missing since it is our target
    if TARGET in df.columns:
        df = df.dropna(subset=[TARGET])
        
    return df

def clean_and_impute(df, is_training=True):
    """
    Cleans raw DataFrame by removing ID and handling missing values.
    Returns cleaned DataFrame.
    """
    df_clean = df.copy()
    
    # Drop CustomerID if present
    if 'CustomerID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['CustomerID'])
        
    # Standardize column names
    df_clean.columns = df_clean.columns.str.strip()
    
    # Impute missing numericals with median
    for col in NUMERICAL_COLS:
        if col in df_clean.columns:
            median_val = df_clean[col].median() if is_training else 35.0 # fallback default
            df_clean[col] = df_clean[col].fillna(median_val)
            
    # Impute missing categoricals with mode
    for col in CATEGORICAL_COLS:
        if col in df_clean.columns:
            mode_val = df_clean[col].mode()[0] if is_training else 'Standard'
            df_clean[col] = df_clean[col].fillna(mode_val)
            
    # Remove duplicates in training
    if is_training:
        df_clean = df_clean.drop_duplicates()
        
    return df_clean

def encode_features(df):
    """
    Encodes categorical features using pre-defined ordinal/binary mappings.
    """
    df_encoded = df.copy()
    
    # Apply maps, handling unseen values gracefully
    if 'Gender' in df_encoded.columns:
        df_encoded['Gender'] = df_encoded['Gender'].map(GENDER_MAP).fillna(0).astype(int)
        
    if 'Subscription Type' in df_encoded.columns:
        df_encoded['Subscription Type'] = df_encoded['Subscription Type'].map(SUBSCRIPTION_MAP).fillna(1).astype(int)
        
    if 'Contract Length' in df_encoded.columns:
        df_encoded['Contract Length'] = df_encoded['Contract Length'].map(CONTRACT_MAP).fillna(1).astype(int)
        
    return df_encoded

def preprocess_pipeline(df, is_training=True, scaler=None, save_scaler_path='models/scaler.pkl'):
    """
    Runs the entire preprocessing pipeline: cleaning, encoding, and scaling.
    If is_training is True, fits and saves a new StandardScaler.
    If is_training is False, loads and uses an existing StandardScaler.
    Returns preprocessed features (X) and targets (y) if present.
    """
    # 1. Clean and impute
    df_clean = clean_and_impute(df, is_training=is_training)
    
    # 2. Encode categorical variables
    df_encoded = encode_features(df_clean)
    
    # Separate target
    y = df_encoded[TARGET].astype(int) if TARGET in df_encoded.columns else None
    
    # Select features
    X = df_encoded[[col for col in FEATURES if col in df_encoded.columns]]
    
    # 3. Scaling numerical features
    if is_training:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        # Scale numerical variables
        X_scaled = X.copy()
        X_scaled[NUMERICAL_COLS] = scaler.fit_transform(X_scaled[NUMERICAL_COLS])
        # Save scaler
        os.makedirs(os.path.dirname(save_scaler_path), exist_ok=True)
        joblib.dump(scaler, save_scaler_path)
        # Also copy to root level to respect folder structure requirements
        joblib.dump(scaler, 'scaler.pkl')
    else:
        if scaler is None:
            if os.path.exists(save_scaler_path):
                scaler = joblib.load(save_scaler_path)
            elif os.path.exists('scaler.pkl'):
                scaler = joblib.load('scaler.pkl')
            else:
                raise FileNotFoundError("Scaler artifact not found! Train model first.")
        
        X_scaled = X.copy()
        X_scaled[NUMERICAL_COLS] = scaler.transform(X_scaled[NUMERICAL_COLS])
        
    return X_scaled, y, scaler

def apply_plotly_theme(fig):
    """Applies a premium dark styling theme to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor='rgba(15, 23, 42, 0.95)',  # Glassmorphism dark slate
        plot_bgcolor='rgba(15, 23, 42, 0.95)',
        font=dict(color='#F8FAFC', family='Outfit, Inter, sans-serif'),
        title=dict(font=dict(size=18, color='#38BDF8')), # Cyan color
        legend=dict(
            bgcolor='rgba(30, 41, 59, 0.5)',
            bordercolor='rgba(255, 255, 255, 0.1)',
            borderwidth=1,
            font=dict(color='#E2E8F0')
        ),
        xaxis=dict(
            gridcolor='rgba(255, 255, 255, 0.05)',
            linecolor='rgba(255, 255, 255, 0.1)',
            tickfont=dict(color='#94A3B8')
        ),
        yaxis=dict(
            gridcolor='rgba(255, 255, 255, 0.05)',
            linecolor='rgba(255, 255, 255, 0.1)',
            tickfont=dict(color='#94A3B8')
        )
    )
    return fig

def get_gradient_colors():
    """Returns elegant colors for plotting."""
    return {
        'primary': '#38BDF8',   # Sky Cyan
        'secondary': '#C084FC', # Light Purple
        'success': '#34D399',   # Emerald Green
        'danger': '#F87171',    # Soft Red
        'warning': '#FBBF24',   # Amber Yellow
        'gray': '#64748B',      # Slate Gray
        'gradient_seq': ['#38BDF8', '#818CF8', '#C084FC'] # Sky to Indigo to Purple
    }
