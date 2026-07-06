import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import io

# Import utils
from utils import (
    load_raw_data, clean_and_impute, encode_features, preprocess_pipeline,
    apply_plotly_theme, get_gradient_colors, FEATURES, NUMERICAL_COLS, 
    CATEGORICAL_COLS, TARGET, GENDER_MAP, SUBSCRIPTION_MAP, CONTRACT_MAP,
    REV_GENDER_MAP, REV_SUBSCRIPTION_MAP, REV_CONTRACT_MAP
)

# Page configuration
st.set_page_config(
    page_title="Loopwise | Customer Churn Analytics",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium UI Styling
def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', 'Inter', sans-serif;
        }
        
        .main {
            background-color: #0B0F19;
            color: #F8FAFC;
        }
        
        /* Glassmorphism Card Style */
        .glass-card {
            background: rgba(17, 24, 39, 0.65);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            transition: transform 0.3s ease, border-color 0.3s ease;
        }
        
        .glass-card:hover {
            transform: translateY(-4px);
            border-color: rgba(56, 189, 248, 0.4); /* Sky Cyan glow */
        }
        
        /* Stats Grid styling */
        .stat-label {
            color: #94A3B8;
            font-size: 0.9rem;
            margin-bottom: 4px;
            font-weight: 500;
        }
        .metric-val {
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #38BDF8 0%, #C084FC 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        /* Gradient Button */
        div.stButton > button {
            background: linear-gradient(135deg, #38BDF8 0%, #818CF8 50%, #C084FC 100%);
            color: white !important;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            font-weight: 600;
            font-size: 1.05rem;
            box-shadow: 0 4px 15px rgba(56, 189, 248, 0.25);
            transition: all 0.3s ease;
            width: 100%;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(56, 189, 248, 0.4);
            border: none !important;
        }
        
        /* Risk Alert Cards */
        .risk-card-high {
            background: rgba(239, 68, 68, 0.12);
            border-radius: 12px;
            border: 1px solid rgba(239, 68, 68, 0.35);
            padding: 20px;
            margin-top: 15px;
            box-shadow: 0 4px 20px rgba(239, 68, 68, 0.15);
        }
        .risk-card-high h3 {
            color: #EF4444 !important;
            margin-top: 0px;
        }
        
        .risk-card-low {
            background: rgba(16, 185, 129, 0.12);
            border-radius: 12px;
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 20px;
            margin-top: 15px;
            box-shadow: 0 4px 20px rgba(16, 185, 129, 0.15);
        }
        .risk-card-low h3 {
            color: #10B981 !important;
            margin-top: 0px;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        
        /* Hide default Streamlit elements for clean aesthetic */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        </style>
    """, unsafe_allow_html=True)

# Helper to load models & artifacts
@st.cache_resource
def load_model_artifacts():
    try:
        model = joblib.load('models/best_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        features = joblib.load('models/features.pkl')
        return model, scaler, features
    except Exception:
        # Fallback if in root directory
        try:
            model = joblib.load('best_model.pkl')
            scaler = joblib.load('scaler.pkl')
            return model, scaler, FEATURES
        except Exception as e:
            return None, None, None

@st.cache_data
def get_dataset():
    df = load_raw_data('customer_data.csv')
    return df

# Initialize Session State
if 'prediction_history' not in st.session_state:
    st.session_state['prediction_history'] = []

def main():
    inject_custom_css()
    
    # Check if artifacts exist
    model, scaler, features = load_model_artifacts()
    
    # Sidebar
    st.sidebar.markdown(
        "<div style='text-align: center; margin-bottom: 20px;'>"
        "<h2>LOOPWISE</h2>"
        "<p style='color:#64748B; font-size:0.85rem;'>Customer Retention Engine</p>"
        "</div>",
        unsafe_allow_html=True
    )
    
    if os.path.exists("assets/logo.png"):
        st.sidebar.image("assets/logo.png", use_container_width=True)
        
    st.sidebar.markdown("---")
    
    # Sidebar navigation
    page = st.sidebar.radio(
        "Navigation Menu",
        ["🏠 Home", "📊 Data Explorer", "📈 Visualizations", "🤖 Prediction", "📉 Model Performance", "ℹ About"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<div style='color: #64748B; font-size: 0.8rem; text-align: center;'>"
        "Developed by Antigravity AI<br>© 2026 Loopwise Inc."
        "</div>",
        unsafe_allow_html=True
    )
    
    # Load dataset for statistics
    try:
        df = get_dataset()
    except Exception as e:
        st.error(f"Error loading dataset: {e}. Please make sure 'customer_data.csv' is present.")
        return
        
    if page == "🏠 Home":
        show_home(df, model)
    elif page == "📊 Data Explorer":
        show_data_explorer(df)
    elif page == "📈 Visualizations":
        show_visualizations(df)
    elif page == "🤖 Prediction":
        if model is None:
            st.warning("⚠️ Model files not found. Please run the model training first (`python train_model.py`) to build and serialize the model.")
        else:
            show_prediction(df, model, scaler)
    elif page == "📉 Model Performance":
        show_performance()
    elif page == "ℹ About":
        show_about()

# ----------------- HOME PAGE -----------------
def show_home(df, model):
    st.markdown("<h1 style='background: linear-gradient(135deg, #38BDF8 0%, #C084FC 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>Loopwise Customer Churn Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94A3B8; font-size: 1.15rem; margin-bottom: 30px;'>An advanced predictive analytics platform designed to uncover churn risks, optimize customer retention strategies, and drive portfolio growth.</p>", unsafe_allow_html=True)
    
    # Stats cards
    total_customers = len(df)
    churn_rate = (df['Churn'] == 1).mean() * 100
    avg_tenure = df['Tenure'].mean()
    avg_spend = df['Total Spend'].mean()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="glass-card"><div class="stat-label">Total Customers Analysed</div><div class="metric-val">{total_customers:,}</div></div>', 
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f'<div class="glass-card"><div class="stat-label">Global Churn Rate</div><div class="metric-val">{churn_rate:.2f}%</div></div>', 
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f'<div class="glass-card"><div class="stat-label">Average Tenure (Months)</div><div class="metric-val">{avg_tenure:.1f}</div></div>', 
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            f'<div class="glass-card"><div class="stat-label">Average Total Spend</div><div class="metric-val">${avg_spend:.2f}</div></div>', 
            unsafe_allow_html=True
        )
        
    st.markdown("### Executive Overview & Objectives")
    col_l, col_r = st.columns([2, 1])
    
    with col_l:
        st.markdown("""
        In modern subscription services, customer retention is the single most critical driver of sustainable profitability. 
        **Loopwise** empowers customer success teams, marketing leads, and executives with high-fidelity churn risk predictions before customers make the final decision to leave.
        
        #### Platform Objectives:
        - **Identify High-Risk Accounts**: Spot warning signals such as payment delays or sudden support call spikes.
        - **Optimize Marketing Spend**: Focus discount programs and proactive interventions on customer segments that actually need them.
        - **Enhance Operational Efficiencies**: Map customer friction points across contract types and support channels to optimize the service funnel.
        """)
        
    with col_r:
        if model is not None:
            best_model_name = "Chose Best Classifier"
            if os.path.exists('models/model_comparison.csv'):
                comp_df = pd.read_csv('models/model_comparison.csv')
                # Find best model
                comp_df['Selection_Metric'] = 0.5 * comp_df['F1 Score'] + 0.5 * comp_df['ROC AUC']
                best_model_name = comp_df.sort_values(by='Selection_Metric', ascending=False).iloc[0]['Model']
                
            st.markdown(
                f"""
                <div class="glass-card" style="border-color: rgba(192, 132, 252, 0.4);">
                <h4 style="color:#C084FC; margin-top:0px;">Active Intelligence Model</h4>
                <p style="font-size:0.95rem; margin-bottom:5px;"><b>Classifier:</b> {best_model_name}</p>
                <p style="font-size:0.95rem; margin-bottom:5px;"><b>Features Configured:</b> 10 dimensions</p>
                <p style="font-size:0.85rem; color:#64748B;">Ready to make real-time predictions and batch inference reports.</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div class="glass-card" style="border-color: rgba(239, 68, 68, 0.4);">
                <h4 style="color:#EF4444; margin-top:0px;">Model Offline</h4>
                <p style="font-size:0.85rem; color:#94A3B8;">Please train the model from your terminal to upload predictive intelligence metrics.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

# ----------------- DATA EXPLORER PAGE -----------------
def show_data_explorer(df):
    st.markdown("## 📊 Interactive Data Explorer")
    st.markdown("Inspect, search, filter, and export the training customer portfolio dataset.")
    
    # Filter controls in columns
    col1, col2, col3 = st.columns(3)
    with col1:
        gender_filter = st.multiselect("Gender", options=df['Gender'].dropna().unique(), default=df['Gender'].dropna().unique())
    with col2:
        contract_filter = st.multiselect("Contract Length", options=df['Contract Length'].dropna().unique(), default=df['Contract Length'].dropna().unique())
    with col3:
        subscription_filter = st.multiselect("Subscription Type", options=df['Subscription Type'].dropna().unique(), default=df['Subscription Type'].dropna().unique())
        
    # Search bar & numerical ranges
    col4, col5 = st.columns([2, 1])
    with col4:
        search_query = st.text_input("Search (Search is matched on exact Customer ID, enter ID e.g., 2, 3)")
    with col5:
        age_range = st.slider("Age Range", int(df['Age'].min()), int(df['Age'].max()), (int(df['Age'].min()), int(df['Age'].max())))
        
    # Apply filters
    filtered_df = df[
        (df['Gender'].isin(gender_filter)) &
        (df['Contract Length'].isin(contract_filter)) &
        (df['Subscription Type'].isin(subscription_filter)) &
        (df['Age'] >= age_range[0]) &
        (df['Age'] <= age_range[1])
    ]
    
    if search_query:
        try:
            val = int(search_query)
            filtered_df = filtered_df[filtered_df['CustomerID'] == val]
        except ValueError:
            st.warning("CustomerID must be numeric.")
            
    # Show statistics summary
    st.markdown("### Summary Statistics")
    st.dataframe(filtered_df.describe().T, use_container_width=True)
    
    # Data table
    st.markdown(f"### Filtered Records ({len(filtered_df):,} customers found)")
    
    # Pagination or slice dataset to keep rendering fast
    max_rows = min(500, len(filtered_df))
    st.dataframe(filtered_df.head(max_rows), use_container_width=True)
    if len(filtered_df) > max_rows:
        st.info(f"Showing the first {max_rows} rows. Use the download CSV option below to extract the complete filtered set.")
        
    # Download CSV
    csv_data = filtered_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Dataset (CSV)",
        data=csv_data,
        file_name="loopwise_filtered_customers.csv",
        mime="text/csv"
    )

# ----------------- VISUALIZATIONS PAGE -----------------
def show_visualizations(df):
    st.markdown("## 📈 Portfolio Visualizations")
    st.markdown("Interactive visualizations highlighting primary insights and features impacting customer churn.")
    
    colors = get_gradient_colors()
    
    # Row 1: Churn Dist & Gender Dist
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn Distribution
        churn_counts = df['Churn'].value_counts().reset_index()
        churn_counts['Churn'] = churn_counts['Churn'].map({0: 'Retained', 1: 'Churned'})
        fig_churn = px.pie(
            churn_counts, values='count', names='Churn', 
            title="Churn Distribution Overview",
            color='Churn', color_discrete_map={'Retained': colors['success'], 'Churned': colors['danger']}
        )
        st.plotly_chart(apply_plotly_theme(fig_churn), use_container_width=True)
        
    with col2:
        # Gender Distribution
        gender_churn = df.groupby(['Gender', 'Churn']).size().reset_index(name='Count')
        gender_churn['Churn'] = gender_churn['Churn'].map({0: 'Retained', 1: 'Churned'})
        fig_gender = px.bar(
            gender_churn, x='Gender', y='Count', color='Churn',
            barmode='group', title="Gender Distribution by Churn Status",
            color_discrete_map={'Retained': colors['success'], 'Churned': colors['danger']}
        )
        st.plotly_chart(apply_plotly_theme(fig_gender), use_container_width=True)
        
    # Row 2: Age Distribution & Contract Length
    col3, col4 = st.columns(2)
    with col3:
        # Age Distribution
        fig_age = px.histogram(
            df, x='Age', color='Churn', marginal='box',
            title='Age Distribution by Churn Status',
            color_discrete_sequence=[colors['success'], colors['danger']]
        )
        st.plotly_chart(apply_plotly_theme(fig_age), use_container_width=True)
        
    with col4:
        # Contract Length vs Churn
        contract_churn = df.groupby(['Contract Length', 'Churn']).size().reset_index(name='Count')
        contract_churn['Churn'] = contract_churn['Churn'].map({0: 'Retained', 1: 'Churned'})
        fig_contract = px.bar(
            contract_churn, x='Contract Length', y='Count', color='Churn',
            barmode='group', title="Contract Length Analysis",
            color_discrete_map={'Retained': colors['success'], 'Churned': colors['danger']}
        )
        st.plotly_chart(apply_plotly_theme(fig_contract), use_container_width=True)
        
    # Row 3: Subscription Type Analysis & Monthly Spend (Feature Engineered)
    col5, col6 = st.columns(2)
    with col5:
        sub_churn = df.groupby(['Subscription Type', 'Churn']).size().reset_index(name='Count')
        sub_churn['Churn'] = sub_churn['Churn'].map({0: 'Retained', 1: 'Churned'})
        fig_sub = px.bar(
            sub_churn, x='Subscription Type', y='Count', color='Churn',
            barmode='group', title="Subscription Type Analysis",
            color_discrete_map={'Retained': colors['success'], 'Churned': colors['danger']}
        )
        st.plotly_chart(apply_plotly_theme(fig_sub), use_container_width=True)
        
    with col6:
        # Add engineered monthly spend: Total Spend / (Tenure + 1)
        df_spend = df.copy()
        df_spend['Monthly Spend'] = df_spend['Total Spend'] / (df_spend['Tenure'] + 1)
        fig_spend = px.box(
            df_spend, x='Churn', y='Monthly Spend', points="outliers",
            title="Monthly Spend Analysis (Total Spend / Tenure)",
            color='Churn', color_discrete_sequence=[colors['success'], colors['danger']]
        )
        st.plotly_chart(apply_plotly_theme(fig_spend), use_container_width=True)
        
    # Row 4: Support Calls vs Churn & Payment Delay vs Churn
    col7, col8 = st.columns(2)
    with col7:
        support_churn = df.groupby(['Support Calls', 'Churn']).size().reset_index(name='Count')
        support_churn['Churn'] = support_churn['Churn'].map({0: 'Retained', 1: 'Churned'})
        fig_support = px.bar(
            support_churn, x='Support Calls', y='Count', color='Churn',
            barmode='stack', title="Support Calls count by Churn Status",
            color_discrete_map={'Retained': colors['success'], 'Churned': colors['danger']}
        )
        st.plotly_chart(apply_plotly_theme(fig_support), use_container_width=True)
        
    with col8:
        delay_churn = df.groupby(['Payment Delay', 'Churn']).size().reset_index(name='Count')
        delay_churn['Churn'] = delay_churn['Churn'].map({0: 'Retained', 1: 'Churned'})
        fig_delay = px.bar(
            delay_churn, x='Payment Delay', y='Count', color='Churn',
            barmode='stack', title="Payment Delay count by Churn Status",
            color_discrete_map={'Retained': colors['success'], 'Churned': colors['danger']}
        )
        st.plotly_chart(apply_plotly_theme(fig_delay), use_container_width=True)
        
    # Row 5: Heatmap & Pair Plot selection
    col9, col10 = st.columns(2)
    with col9:
        st.markdown("#### Correlation Heatmap")
        df_encoded_stats = encode_features(clean_and_impute(df))
        corr = df_encoded_stats.corr()
        fig_corr = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            title="Pearson Correlation Coefficient Matrix",
            color_continuous_scale='RdBu_r'
        )
        st.plotly_chart(apply_plotly_theme(fig_corr), use_container_width=True)
        
    with col10:
        st.markdown("#### Dynamic Pairwise Scatter Plot")
        # Subsample to keep rendering fast
        df_sub = df.sample(n=2000, random_state=42) if len(df) > 2000 else df
        
        # User chooses the axes
        feat_x = st.selectbox("Select X Axis Feature", options=NUMERICAL_COLS, index=0)
        feat_y = st.selectbox("Select Y Axis Feature", options=NUMERICAL_COLS, index=5)
        
        fig_scatter = px.scatter(
            df_sub, x=feat_x, y=feat_y, color='Churn',
            opacity=0.6, title=f"Pairwise relationship: {feat_x} vs {feat_y} (Sample of 2000)",
            color_discrete_sequence=[colors['success'], colors['danger']]
        )
        st.plotly_chart(apply_plotly_theme(fig_scatter), use_container_width=True)
        
    # Histograms & Boxplots tab-selector
    st.markdown("### 📊 Custom Feature Distribution Inspector")
    col_feat, col_chart = st.columns(2)
    with col_feat:
        feature_selected = st.selectbox("Select Feature to Inspect", options=NUMERICAL_COLS, index=1)
    with col_chart:
        chart_type = st.radio("Chart Type", options=["Boxplot", "Histogram"], horizontal=True)
        
    if chart_type == "Boxplot":
        fig_custom = px.box(
            df, x='Churn', y=feature_selected, color='Churn',
            title=f"{feature_selected} distribution grouped by Churn",
            color_discrete_sequence=[colors['success'], colors['danger']]
        )
    else:
        fig_custom = px.histogram(
            df, x=feature_selected, color='Churn', barmode='overlay', nbins=50,
            title=f"{feature_selected} overlay distribution by Churn",
            color_discrete_sequence=[colors['success'], colors['danger']]
        )
    st.plotly_chart(apply_plotly_theme(fig_custom), use_container_width=True)
    
    # Feature Importance (if exported)
    if os.path.exists('models/feature_importance.csv'):
        st.markdown("### 🤖 Feature Importance")
        fi_df = pd.read_csv('models/feature_importance.csv')
        fig_fi = px.bar(
            fi_df, x='Importance', y='Feature', orientation='h',
            title="Feature Importance Ranking",
            color='Importance', color_continuous_scale=colors['gradient_seq']
        )
        # Sort values
        fig_fi.update_layout(yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(apply_plotly_theme(fig_fi), use_container_width=True)

# ----------------- PREDICTION PAGE -----------------
def show_prediction(df, model, scaler):
    st.markdown("## 🤖 Customer Churn Prediction Engine")
    
    colors = get_gradient_colors()
    
    tab_single, tab_batch = st.tabs(["👤 Single Customer Prediction", "📂 Batch CSV Prediction"])
    
    with tab_single:
        st.markdown("### Input Customer Profile")
        
        # User input fields
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age", 18, 90, 35)
            gender = st.selectbox("Gender", options=["Female", "Male"])
            tenure = st.slider("Tenure (Months)", 1, 72, 24)
        with col2:
            usage = st.slider("Usage Frequency (Days/Month)", 1, 30, 15)
            support = st.slider("Support Calls", 0, 20, 2)
            delay = st.slider("Payment Delay (Days)", 0, 30, 4)
        with col3:
            sub_type = st.selectbox("Subscription Type", options=["Basic", "Standard", "Premium"])
            contract = st.selectbox("Contract Length", options=["Monthly", "Quarterly", "Annual"])
            spend = st.number_input("Total Spend ($)", min_value=0.0, max_value=20000.0, value=500.0, step=50.0)
            
        last_inter = st.slider("Last Interaction (Days ago)", 0, 30, 12)
        
        if st.button("🔮 Predict Churn Risk"):
            # 1. Structure the input
            input_dict = {
                'Age': age,
                'Gender': gender,
                'Tenure': tenure,
                'Usage Frequency': usage,
                'Support Calls': support,
                'Payment Delay': delay,
                'Subscription Type': sub_type,
                'Contract Length': contract,
                'Total Spend': spend,
                'Last Interaction': last_inter
            }
            
            input_df = pd.DataFrame([input_dict])
            
            # Preprocess the input
            input_encoded = encode_features(input_df)
            
            # Align features order
            input_features = input_encoded[FEATURES]
            
            # Scale numerical features
            input_scaled = input_features.copy()
            input_scaled[NUMERICAL_COLS] = scaler.transform(input_scaled[NUMERICAL_COLS])
            
            # Predict
            pred = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0][1]
            risk_pct = prob * 100
            
            # Add to history
            history_record = input_dict.copy()
            history_record['Predicted Churn'] = "Yes" if pred == 1 else "No"
            history_record['Churn Probability'] = f"{risk_pct:.2f}%"
            st.session_state['prediction_history'].append(history_record)
            
            # Visual presentation
            col_res, col_gauge = st.columns([1, 1])
            with col_res:
                if pred == 1:
                    st.markdown(
                        f"""
                        <div class="risk-card-high">
                            <h3>🚨 HIGH CHURN RISK</h3>
                            <p style="font-size: 1.1rem; margin-bottom: 8px;">The customer shows high probability of leaving the subscription.</p>
                            <p style="font-size: 1.3rem; font-weight: 700; color: #F87171;">Risk Percentage: {risk_pct:.1f}%</p>
                            <p style="font-size: 0.95rem; color: #94A3B8;">Confidence Score: {(risk_pct if risk_pct > 50 else 100 - risk_pct):.1f}%</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="risk-card-low">
                            <h3>✅ LOW CHURN RISK</h3>
                            <p style="font-size: 1.1rem; margin-bottom: 8px;">The customer is stable and likely to stay active.</p>
                            <p style="font-size: 1.3rem; font-weight: 700; color: #34D399;">Risk Percentage: {risk_pct:.1f}%</p>
                            <p style="font-size: 0.95rem; color: #94A3B8;">Confidence Score: {(risk_pct if risk_pct > 50 else 100 - risk_pct):.1f}%</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                # Explainability rules
                st.markdown("#### Primary Churn Risk Factors:")
                reasons = []
                if support > 4:
                    reasons.append(f"⚠️ **High Support Calls ({support})**: Frequent support queries correlate heavily with customer frustration.")
                if delay > 15:
                    reasons.append(f"⚠️ **Payment Delay ({delay} days)**: Significant payment lag indicates potential credit or service cancellation tendencies.")
                if contract == "Monthly":
                    reasons.append("⚠️ **Monthly Contract**: Short-term monthly plans exhibit 3x higher churn risk than annual commitments.")
                if usage < 5:
                    reasons.append(f"⚠️ **Low Usage Frequency ({usage} days/mo)**: Lack of engagement is a leading indicator of churn.")
                if last_inter > 20:
                    reasons.append(f"⚠️ **High Inactivity ({last_inter} days)**: No contact in over 20 days shows active disengagement.")
                
                if not reasons:
                    reasons.append("🟢 **Healthy Customer Profile**: Features represent high utilization and active status.")
                    
                for r in reasons:
                    st.write(r)
                    
            with col_gauge:
                # Gauge Chart
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = risk_pct,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Probability Gauge", 'font': {'size': 20, 'color': '#E2E8F0'}},
                    number = {'suffix': "%", 'font': {'color': '#F8FAFC'}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
                        'bar': {'color': "#38BDF8"},
                        'bgcolor': "rgba(30, 41, 59, 0.5)",
                        'borderwidth': 2,
                        'bordercolor': "rgba(255, 255, 255, 0.1)",
                        'steps': [
                            {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.25)'},
                            {'range': [30, 70], 'color': 'rgba(251, 191, 36, 0.25)'},
                            {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.25)'}
                        ],
                    }
                ))
                st.plotly_chart(apply_plotly_theme(fig_gauge), use_container_width=True)
                
        # History Table
        if st.session_state['prediction_history']:
            st.markdown("### Prediction History Log")
            hist_df = pd.DataFrame(st.session_state['prediction_history'])
            st.dataframe(hist_df, use_container_width=True)
            
            # Export Prediction History
            csv_hist = hist_df.to_csv(index=False)
            st.download_button(
                label="📥 Export Prediction History (CSV)",
                data=csv_hist,
                file_name="loopwise_prediction_history.csv",
                mime="text/csv"
            )
            
    with tab_batch:
        st.markdown("### Upload CSV File for Batch Prediction")
        st.markdown("Upload a CSV file containing customer details. The file must match the original feature columns structure.")
        
        # Sample CSV layout download
        sample_df = df[FEATURES].head(3)
        sample_csv = sample_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Template CSV",
            data=sample_csv,
            file_name="loopwise_batch_template.csv",
            mime="text/csv"
        )
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        
        if uploaded_file is not None:
            # Load CSV
            batch_raw = pd.read_csv(uploaded_file)
            st.success(f"File uploaded successfully! Loaded {len(batch_raw)} rows.")
            
            try:
                # Preprocess batch
                batch_cleaned = clean_and_impute(batch_raw, is_training=False)
                batch_encoded = encode_features(batch_cleaned)
                
                # Align features
                batch_features = batch_encoded[FEATURES]
                
                # Scale
                batch_scaled = batch_features.copy()
                batch_scaled[NUMERICAL_COLS] = scaler.transform(batch_scaled[NUMERICAL_COLS])
                
                # Inference
                preds = model.predict(batch_scaled)
                probs = model.predict_proba(batch_scaled)[:, 1]
                
                # Attach results
                batch_raw['Predicted_Churn'] = preds
                batch_raw['Churn_Probability'] = probs
                batch_raw['Risk_Label'] = batch_raw['Predicted_Churn'].map({0: 'Low Risk', 1: 'High Risk'})
                
                # Visual success indicator
                st.markdown("### Batch Prediction Results")
                
                # Stats
                high_risk_count = int((preds == 1).sum())
                high_risk_pct = high_risk_count / len(preds) * 100
                
                col_b1, col_b2, col_b3 = st.columns(3)
                with col_b1:
                    st.markdown(f'<div class="glass-card"><div class="stat-label">Batch Size</div><div class="metric-val">{len(preds)}</div></div>', unsafe_allow_html=True)
                with col_b2:
                    st.markdown(f'<div class="glass-card"><div class="stat-label">High Risk Customers</div><div class="metric-val" style="background: linear-gradient(135deg, #F87171 0%, #EF4444 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{high_risk_count}</div></div>', unsafe_allow_html=True)
                with col_b3:
                    st.markdown(f'<div class="glass-card"><div class="stat-label">High Risk Percentage</div><div class="metric-val" style="background: linear-gradient(135deg, #F87171 0%, #EF4444 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{high_risk_pct:.1f}%</div></div>', unsafe_allow_html=True)
                
                # Show results table preview
                st.dataframe(batch_raw.head(100), use_container_width=True)
                if len(batch_raw) > 100:
                    st.info(f"Showing the first 100 rows. Use the download button below to extract all predicted values.")
                
                # Download results CSV
                results_csv = batch_raw.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predicted Results (CSV)",
                    data=results_csv,
                    file_name="loopwise_batch_predictions_output.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"Error processing CSV: {e}. Please ensure the columns match the required template schema: {FEATURES}")

# ----------------- PERFORMANCE PAGE -----------------
def show_performance():
    st.markdown("## 📉 Model Performance & Validation Dashboard")
    st.markdown("Evaluate evaluation metrics, model comparison reports, and model explainability indicators.")
    
    colors = get_gradient_colors()
    
    # Check if files exist
    if not os.path.exists('models/model_comparison.csv'):
        st.warning("⚠️ Model comparison data not found. Please train models first to export performance indicators.")
        return
        
    comp_df = pd.read_csv('models/model_comparison.csv')
    
    # 1. Model Comparison Chart
    st.markdown("### Classifier Performance Comparison")
    melted_comp = comp_df.melt(id_vars='Model', value_vars=['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC'])
    fig_comp = px.bar(
        melted_comp, x='Model', y='value', color='variable',
        barmode='group', title="Comparison of Classifiers on Test Set",
        labels={'value': 'Metric Score', 'variable': 'Metric Type'},
        color_discrete_sequence=colors['gradient_seq'] + ['#34D399', '#F87171']
    )
    st.plotly_chart(apply_plotly_theme(fig_comp), use_container_width=True)
    
    st.markdown("### Performance Comparison Table")
    st.dataframe(comp_df, use_container_width=True)
    
    # 2. Confusion Matrix & ROC Curve of Best Model
    st.markdown("---")
    st.markdown("### Active Best Model Diagnostics")
    
    col_cm, col_roc = st.columns(2)
    
    with col_cm:
        if os.path.exists('models/best_model_cm.pkl'):
            cm = joblib.load('models/best_model_cm.pkl')
            fig_cm = px.imshow(
                cm, text_auto=True,
                labels=dict(x="Predicted Label", y="True Label", color="Count"),
                x=['Retained', 'Churned'], y=['Retained', 'Churned'],
                title="Confusion Matrix (Best Model)",
                color_continuous_scale='Purples'
            )
            st.plotly_chart(apply_plotly_theme(fig_cm), use_container_width=True)
        else:
            st.info("Confusion matrix files missing.")
            
    with col_roc:
        if os.path.exists('models/best_model_roc.pkl'):
            roc_points = joblib.load('models/best_model_roc.pkl')
            fpr = roc_points['fpr']
            tpr = roc_points['tpr']
            
            fig_roc = go.Figure()
            # ROC line
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode='lines',
                name='Best Model ROC',
                line=dict(color=colors['primary'], width=3)
            ))
            # Baseline
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode='lines',
                name='Baseline (Random)',
                line=dict(color=colors['gray'], width=1.5, dash='dash')
            ))
            fig_roc.update_layout(
                title='ROC Curve (Receiver Operating Characteristic)',
                xaxis_title='False Positive Rate (FPR)',
                yaxis_title='True Positive Rate (TPR)'
            )
            st.plotly_chart(apply_plotly_theme(fig_roc), use_container_width=True)
        else:
            st.info("ROC Curve points file missing.")

    # 3. Classification Report
    if os.path.exists('models/best_model_report.pkl'):
        st.markdown("### Classification Report")
        report = joblib.load('models/best_model_report.pkl')
        
        # Format report into clean dataframe
        report_data = []
        for label, metrics in report.items():
            if isinstance(metrics, dict):
                report_data.append({
                    'Class/Metric': label,
                    'Precision': metrics.get('precision'),
                    'Recall': metrics.get('recall'),
                    'F1-Score': metrics.get('f1-score'),
                    'Support': int(metrics.get('support', 0))
                })
        
        rep_df = pd.DataFrame(report_data)
        st.dataframe(rep_df, use_container_width=True)

# ----------------- ABOUT PAGE -----------------
def show_about():
    st.markdown("## ℹ About Loopwise Customer Churn Platform")
    
    st.markdown("""
    This project is an industry-grade customer churn predictive engine designed to showcase enterprise-level machine learning implementations.
    
    ### Pipeline Architecture
    
    1. **Data Preprocessing**: Handles duplicates, imputes missing values using statistical estimators (median & mode), detects outliers using the IQR range, encodes categorical strings to ordinal mappings, and fits a standard scaling pipeline.
    2. **Model Space Exploration**: Explores multiple classifiers including Linear models (Logistic Regression), trees (Decision Trees, Random Forests), Distance-based models (KNN), Probabilistic models (Naive Bayes), and Boosting models (Gradient Boosting, XGBoost).
    3. **Evaluation Metrics**: Compares models based on Accuracy, Precision, Recall, Balanced F1-Score, and Area under ROC curve to optimize business profit objectives (minimizing false negatives).
    4. **Deployment**: Deployed via Streamlit using responsive glassmorphic interfaces, Plotly charts, prediction histories, and batch uploading services.
    
    ### Technologies Used
    - **Language**: Python 3.14
    - **Modeling**: Scikit-Learn, XGBoost
    - **Dashboard**: Streamlit
    - **Visualizations**: Plotly, Seaborn, Matplotlib
    - **Serialization**: Joblib
    
    ### Author Details
    - **Developer**: Antigravity Pair-Programmer (Google DeepMind)
    - **Target Scope**: Enterprise Portfolio Project
    - **GitHub Repository**: [GitHub Link Placeholder (Demo Repository)](https://github.com/placeholder/customer-churn-prediction)
    """)

if __name__ == '__main__':
    main()
