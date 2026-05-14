import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# 1. Page Configuration
st.set_page_config(page_title="Pharmacovigilance AI", layout="wide")

# 2. Data Loading & Model Training (Cached to run only once)
@st.cache
def train_model():
    # Load your dataset
    df = pd.read_csv('final_realistic_dataset_10k.csv')
    
    # Pre-processing (Matching your logic)
    df.fillna(0, inplace=True)
    
    # Drop non-numeric features
    X = df.drop(['Patient_ID', 'Gender', 'Side_Effect'], axis=1)
    y = df['Side_Effect']
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Training the Random Forest
    model = RandomForestClassifier(
        n_estimators=100, 
        criterion='entropy', 
        random_state=42
    )
    model.fit(X_scaled, y)
    
    return model, scaler

# Initialize model and scaler
with st.spinner('Initializing AI Model...'):
    model, scaler = train_model()

# 3. User Interface
st.title("💊 Adverse Drug Reaction (ADR) Predictor")
st.markdown("Enter patient details below to predict risk based on current medications.")

# 4. Input Layout
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics & Diabetes")
    age = st.number_input("Age", min_value=1, max_value=120, value=45)
    met_mg = st.number_input("Metformin (mg)", value=0)
    met_yr = st.number_input("Metformin (years used)", value=0.0)
    tel_mg = st.number_input("Telmisartan (mg)", value=0)
    tel_yr = st.number_input("Telmisartan (years used)", value=0)

with col2:
    st.subheader("Heart & Respiratory")
    ato_mg = st.number_input("Atorvastatin (mg)", value=0)
    ato_yr = st.number_input("Atorvastatin (years used)", value=0)
    mon_mg = st.number_input("Montelukast (mg)", value=0)
    mon_yr = st.number_input("Montelukast (years used)", value=0)
    thy_mg = st.number_input("Thyroxine (mcg)", value=0)
    thy_yr = st.number_input("Thyroxine (years used)", value=0)

with col3:
    st.subheader("Uric Acid, Gout & Others")
    feb_mg = st.number_input("Febuxostat (mg)", value=0)
    feb_yr = st.number_input("Febuxostat (years used)", value=0)
    sar_mg = st.number_input("Saroglitazar (mg)", value=0)
    sar_yr = st.number_input("Saroglitazar (years used)", value=0)
    clo_mg = st.number_input("Clopidogrel (mg)", value=0)
    clo_yr = st.number_input("Clopidogrel (years used)", value=0)
    pan_mg = st.number_input("Pantoprazole (mg)", value=0)
    pan_yr = st.number_input("Pantoprazole (years used)", value=0.0)
    pre_mg = st.number_input("Pregabalin (mg)", value=0)
    pre_yr = st.number_input("Pregabalin (years used)", value=0)

# 5. Prediction Logic
if st.button("Calculate Risk Score"):
    # Create the feature vector in the EXACT order of the CSV columns
    # Order: Age, Met_mg, Met_yr, Tel_mg, Tel_yr, Ato_mg, Ato_yr, Mon_mg, Mon_yr, 
    # Thy_mg, Thy_yr, Feb_mg, Feb_yr, Sar_mg, Sar_yr, Clo_mg, Clo_yr, Pan_mg, Pan_yr, Pre_mg, Pre_yr
    features = np.array([[
        age, met_mg, met_yr, tel_mg, tel_yr, ato_mg, ato_yr, 
        mon_mg, mon_yr, thy_mg, thy_yr, feb_mg, feb_yr, 
        sar_mg, sar_yr, clo_mg, clo_yr, pan_mg, pan_yr, 
        pre_mg, pre_yr
    ]])

    # Transform input using the trained scaler
    features_scaled = scaler.transform(features)
    
    # Get Result
    prediction = model.predict(features_scaled)
    prob = model.predict_proba(features_scaled)[0][1]

    st.divider()
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk Alert**")
        st.progress(prob)
        st.write(f"The model detected a **{prob*100:.1f}%** likelihood of adverse effects.")
    else:
        st.success(f"✅ **Low Risk**")
        st.progress(prob)
        st.write(f"The model detected a **{prob*100:.1f}%** likelihood of adverse effects.")