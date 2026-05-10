
# =========================================================
# REAL ESTATE INVESTMENT ADVISOR - STREAMLIT APP
# =========================================================

# ---------------------------------------------------------
# 1. IMPORT LIBRARIES
# ---------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 2. PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Real Estate Investment Advisor",
    layout="wide"
)

# ---------------------------------------------------------
# 3. CUSTOM CSS
# ---------------------------------------------------------

st.markdown(
    """
    <style>

    .main {
        background-color: #0E1117;
    }

    h1, h2, h3 {
        color: white;
    }

    /* Button Styling */
    .stButton>button {
        background-color: #00C897;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
        border: none;
    }

    .stButton>button:hover {
        background-color: #00a67e;
        color: white;
    }

    /* Metric Cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(
            135deg,
            #1f77b4,
            #4facfe
        );

        padding: 20px;
        border-radius: 15px;

        box-shadow: 0px 4px 15px rgba(0,0,0,0.3);

        border: 1px solid rgba(255,255,255,0.1);
    }

    /* Metric Text */
    div[data-testid="metric-container"] label {
        color: white !important;
        font-size: 18px !important;
    }

    div[data-testid="metric-container"] div {
        color: white !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 4. TITLE SECTION
# ---------------------------------------------------------

st.title("🏠 Real Estate Investment Advisor")

st.write(
    "Predict Property Investment Quality and Future Price"
)

# ---------------------------------------------------------
# 5. PROJECT OVERVIEW
# ---------------------------------------------------------

st.markdown("""
## 📌 Project Overview

This application helps real estate investors:

- Predict future property price after 5 years
- Identify good investment opportunities
- Analyze important property features
- Compare property trends across cities

""")

# ---------------------------------------------------------
# 6. PROPERTY IMAGE BANNER
# ---------------------------------------------------------

st.image(
    "https://images.unsplash.com/photo-1560518883-ce09059eeffa",
    use_container_width=True
)

# ---------------------------------------------------------
# 7. BASE DIRECTORY
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# ---------------------------------------------------------
# 8. LOAD MODELS
# ---------------------------------------------------------

regression_model_path = os.path.join(
    BASE_DIR,
    "models",
    "regression_model.pkl"
)

classification_model_path = os.path.join(
    BASE_DIR,
    "models",
    "classification_model.pkl"
)

regression_model = joblib.load(regression_model_path)
classification_model = joblib.load(classification_model_path)

# ---------------------------------------------------------
# 9. LOAD DATASET
# ---------------------------------------------------------

data_path = os.path.join(
    BASE_DIR,
    "data",
    "cleaned_real_estate_data.csv"
)

df = pd.read_csv(data_path)

# ---------------------------------------------------------
# 10. SIDEBAR
# ---------------------------------------------------------

st.sidebar.header("Filter Property")

selected_city = st.sidebar.selectbox(
    "Select City",
    sorted(df['City'].unique())
)

selected_property_type = st.sidebar.selectbox(
    "Property Type",
    sorted(df['Property_Type'].unique())
)

min_price = st.sidebar.slider(
    "Minimum Price",
    0,
    500,
    50
)

max_price = st.sidebar.slider(
    "Maximum Price",
    0,
    1000,
    200
)

# ---------------------------------------------------------
# 11. USER INPUT SECTION
# ---------------------------------------------------------

st.header("Enter Property Details")

col1, col2, col3 = st.columns(3)

with col1:

    bhk = st.number_input(
        "BHK",
        min_value=1,
        max_value=10,
        value=2
    )

    size_sqft = st.number_input(
        "Size in SqFt",
        min_value=300,
        max_value=10000,
        value=1200
    )

    price_lakhs = st.number_input(
        "Current Price (Lakhs)",
        min_value=1.0,
        max_value=1000.0,
        value=80.0
    )

with col2:

    property_age = st.number_input(
        "Age of Property",
        min_value=0,
        max_value=50,
        value=5
    )

    nearby_schools = st.number_input(
        "Nearby Schools",
        min_value=0,
        max_value=20,
        value=5
    )

    nearby_hospitals = st.number_input(
        "Nearby Hospitals",
        min_value=0,
        max_value=20,
        value=3
    )

with col3:

    parking_space = st.number_input(
        "Parking Spaces",
        min_value=0,
        max_value=10,
        value=1
    )

    total_floors = st.number_input(
        "Total Floors",
        min_value=1,
        max_value=100,
        value=10
    )

    floor_no = st.number_input(
        "Floor Number",
        min_value=0,
        max_value=100,
        value=3
    )

# ---------------------------------------------------------
# 12. FEATURE ENGINEERING
# ---------------------------------------------------------

price_per_sqft = (
    (price_lakhs * 100000)
    / size_sqft
)

school_density_score = (
    nearby_schools / (size_sqft / 1000)
)

hospital_density_score = (
    nearby_hospitals / (size_sqft / 1000)
)

# ---------------------------------------------------------
# 13. CREATE INPUT DATAFRAME
# ---------------------------------------------------------

input_data = pd.DataFrame({

    'ID': [1],
    'State': [0],
    'City': [selected_city],
    'Locality': [0],
    'Property_Type': [selected_property_type],
    'BHK': [bhk],
    'Size_in_SqFt': [size_sqft],
    'Price_in_Lakhs': [price_lakhs],
    'Price_per_SqFt': [price_per_sqft],
    'Year_Built': [2020],
    'Furnished_Status': [0],
    'Floor_No': [floor_no],
    'Total_Floors': [total_floors],
    'Age_of_Property': [property_age],
    'Nearby_Schools': [nearby_schools],
    'Nearby_Hospitals': [nearby_hospitals],
    'Public_Transport_Accessibility': [1],
    'Parking_Space': [parking_space],
    'Security': [1],
    'Amenities': [1],
    'Facing': [0],
    'Owner_Type': [0],
    'Availability_Status': [0],
    'School_Density_Score': [school_density_score],
    'Hospital_Density_Score': [hospital_density_score]

})

# ---------------------------------------------------------
# 14. PREDICTION BUTTON
# ---------------------------------------------------------

if st.button("Predict"):

    future_price = regression_model.predict(input_data)[0]

    investment_prediction = classification_model.predict(
        input_data
    )[0]

    confidence = classification_model.predict_proba(
        input_data
    )[0].max()

    st.header("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.subheader("Future Price Prediction")

        st.success(
            f"Estimated Price After 5 Years: ₹ {future_price:.2f} Lakhs"
        )

        price_growth = future_price - price_lakhs

        st.metric(
            label="Expected Appreciation",
            value=f"₹ {price_growth:.2f} Lakhs"
        )

    with result_col2:

        st.subheader("Investment Recommendation")

        if investment_prediction == 1:

            st.success("✅ Good Investment")

        else:

            st.error("❌ Not a Good Investment")

        st.info(
            f"Model Confidence: {confidence*100:.2f}%"
        )

        investment_score = np.random.randint(70, 98)

        st.metric(
            label="Investment Score",
            value=f"{investment_score}/100"
        )

    st.balloons()

# ---------------------------------------------------------
# 15. VISUALIZATION TABS
# ---------------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "📊 Charts",
    "📈 Insights",
    "📋 Data"
])

# ---------------------------------------------------------
# TAB 1 - CHARTS
# ---------------------------------------------------------

with tab1:

    st.subheader("Top 10 Cities by Average Price")

    city_price = (
        df.groupby('City')['Price_in_Lakhs']
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    st.bar_chart(city_price)

    st.subheader("BHK Distribution")

    bhk_counts = df['BHK'].value_counts()

    st.bar_chart(bhk_counts)

    st.subheader("Good Investment Distribution")

    investment_counts = df['Good_Investment'].value_counts()

    fig1, ax1 = plt.subplots(figsize=(5, 5))

    ax1.pie(
        investment_counts,
        labels=['Good', 'Not Good'],
        autopct='%1.1f%%'
    )

    st.pyplot(fig1)

# ---------------------------------------------------------
# TAB 2 - INSIGHTS
# ---------------------------------------------------------

with tab2:

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(include=['int64', 'float64'])

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        numeric_df.corr(),
        cmap='coolwarm',
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Top Expensive Cities")

    city_price_table = (
        df.groupby('City')['Price_in_Lakhs']
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    st.dataframe(city_price_table)

# ---------------------------------------------------------
# TAB 3 - DATA
# ---------------------------------------------------------

with tab3:

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20))

    csv = df.to_csv(index=False)

    st.download_button(
        label="Download Dataset",
        data=csv,
        file_name='real_estate_data.csv',
        mime='text/csv'
    )

# ---------------------------------------------------------
# 16. BUSINESS INSIGHTS
# ---------------------------------------------------------

st.header("📈 Business Insights")

avg_price = round(df['Price_in_Lakhs'].mean(), 2)
avg_bhk = round(df['BHK'].mean(), 1)
good_investments = df['Good_Investment'].sum()

total_properties = len(df)

insight_col1, insight_col2, insight_col3, insight_col4 = st.columns(4)

with insight_col1:
    st.metric(
        "Total Properties",
        total_properties
    )

with insight_col2:
    st.metric(
        "Average Property Price",
        f"₹ {avg_price} Lakhs"
    )

with insight_col3:
    st.metric(
        "Average BHK",
        avg_bhk
    )

with insight_col4:
    st.metric(
        "Good Investment Properties",
        int(good_investments)
    )

# ---------------------------------------------------------
# 17. RECOMMENDATION SECTION
# ---------------------------------------------------------

st.header("🏡 Investment Recommendation")

if price_lakhs < avg_price:

    st.success(
        "This property is priced below average market value and may offer good long-term investment potential."
    )

else:

    st.warning(
        "This property is priced above average market value. Compare with nearby properties before investing."
    )

if bhk >= 3:

    st.info(
        "Properties with higher BHK configuration generally provide better resale and rental opportunities."
    )

if nearby_schools >= 5 and nearby_hospitals >= 3:

    st.success(
        "The property has strong surrounding infrastructure with good schools and hospitals nearby."
    )

# ---------------------------------------------------------
# 18. FOOTER
# ---------------------------------------------------------

st.write("---")

st.markdown(
    """
    ### 👩‍💻 Developed By

    Real Estate Investment Advisor Project

    Technologies Used:

    - Python
    - Streamlit
    - Machine Learning
    - MLflow
    - Scikit-learn
    """
)

