import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import plotly.express as px

st.set_page_config(page_title="Bangalore House Data PCA", layout="wide")
st.title("Non-Transaction Data PCA Visualization & Preprocessing Steps")
st.subheader("", divider="blue")

# --- Step 1: Upload CSV ---
uploaded_file = st.file_uploader("Upload your CSV file", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Raw Data")
    st.dataframe(df.head())

    # --- Step 2: Remove Duplicates ---
    st.subheader("Step 1: Remove Duplicates")
    st.subheader("", divider="blue")
    duplicates = df.duplicated().sum()
    st.write(f"Number of duplicate rows: {duplicates}")
    df.drop_duplicates(inplace=True)
    st.dataframe(df.head())

    # --- Step 3: Handle Missing Values ---
    st.subheader("Step 2: Handle Missing Values")
    st.subheader("", divider="blue")
    missing_percent = df.isnull().mean() * 100
    st.dataframe(missing_percent)
    
    # Drop rows with missing location/size
    df.dropna(subset=['location', 'size'], inplace=True)
    
    # Fill numeric missing values
    numeric_cols_with_nan = ['bath', 'balcony']
    for col in numeric_cols_with_nan:
        df[col] = df[col].fillna(df[col].median())
    st.write("After handling missing values:")
    st.dataframe(df.head())

    # --- Step 4: Drop unnecessary columns ---
    st.subheader("Step 3: Drop unnecessary columns")
    st.subheader("", divider="blue")
    if 'society' in df.columns:
        df.drop('society', axis=1, inplace=True)
    st.dataframe(df.head())

    # --- Step 5: Clean categorical data ---
    st.subheader("Step 4: Clean Categorical Columns")
    st.subheader("", divider="blue")
    df['area_type'] = df['area_type'].str.strip()
    df['availability'] = df['availability'].str.strip().apply(
        lambda x: 'Ready To Move' if ('Ready To Move' in x or 'Immediate Possession' in x) else 'Not Ready to Move'
    )
    st.dataframe(df[['area_type','availability']].head())

    # --- Step 6: Extract BHK ---
    st.subheader("Step 5: Extract BHK from Size")
    st.subheader("", divider="blue")
    df['BHK'] = df['size'].apply(lambda x: int(str(x).split(' ')[0]))
    df.drop('size', axis=1, inplace=True)
    st.dataframe(df[['BHK']].head())

    # --- Step 7: Clean Location ---
    st.subheader("Step 6: Clean Location")
    st.subheader("", divider="blue")
    df['location'] = df['location'].str.strip()
    location_counts = df['location'].value_counts()
    location_less_than_10 = location_counts[location_counts <= 10].index
    df['location'] = df['location'].apply(lambda x: 'other' if x in location_less_than_10 else x)
    st.write(f"Number of unique locations after cleaning: {df['location'].nunique()}")
    st.dataframe(df[['location']].head())

    # --- Step 8: Convert total_sqft to numeric ---
    st.subheader("Step 7: Convert total_sqft to Numeric")
    st.subheader("", divider="blue")
    def convert_sqft(x):
        x = str(x).strip()
        if x.replace('.', '', 1).isdigit():
            return float(x)
        if '-' in x:
            parts = x.split('-')
            if len(parts) == 2 and parts[0].replace('.', '', 1).isdigit() and parts[1].replace('.', '', 1).isdigit():
                return (float(parts[0]) + float(parts[1])) / 2
        units = {'Sq. Meter': 10.7639, 'Sq. Yards': 9, 'Sq. Yard': 9, 'Sq. Metre': 10.7639, 'Acres': 43560, 'Acre': 43560}
        for unit in units:
            if unit in x:
                num = x.replace(unit, '').strip()
                if num.replace('.', '', 1).isdigit():
                    return float(num) * units[unit]
        return np.nan
    df['total_sqft'] = df['total_sqft'].apply(convert_sqft)
    df.dropna(subset=['total_sqft'], inplace=True)
    st.dataframe(df[['total_sqft']].head())

    # --- Step 9: Remove outliers ---
    st.subheader("Step 8: Remove Outliers")
    st.subheader("", divider="blue")
    numeric_cols = ['total_sqft', 'bath', 'balcony', 'BHK']
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    st.dataframe(df[numeric_cols].head())

    # --- Step 10: Encode categorical variables ---
    st.subheader("Step 9: Encode Categorical Variables")
    st.subheader("", divider="blue")
    categorical_cols = ['area_type','location','availability']
    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])
    st.dataframe(df[categorical_cols].head())

    # --- Step 11: Scale Features ---
    st.subheader("Step 10: Scale Numeric Features")
    st.subheader("", divider="blue")
    scaler = StandardScaler()
    numeric_features = df.drop(columns=['price']).columns
    X = df[numeric_features].values
    y = df['price'].values
    X_scaled = scaler.fit_transform(X)
    st.write("Scaled feature sample:")
    st.dataframe(pd.DataFrame(X_scaled, columns=numeric_features).head())

    # --- Step 12: PCA ---
    st.subheader("Step 11: PCA")
    st.subheader("", divider="blue")
    X_centered = X_scaled - np.mean(X_scaled, axis=0)
    cov_matrix = np.cov(X_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    eigenvalues = eigenvalues[idx]
    n_components = st.slider("Select number of PCA components", 2, 5, 3)
    top_eigenvectors = eigenvectors[:, :n_components]
    X_pca = np.dot(X_centered, top_eigenvectors)
    variance_ratio = eigenvalues[:n_components] / np.sum(eigenvalues)
    st.write("Variance ratio:", variance_ratio)

    # --- Step 13: PCA Visualization ---
    st.subheader("Step 12: PCA Visualization")
    df_pca = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(n_components)])
    if n_components >= 3:
        fig = px.scatter_3d(df_pca, x='PC1', y='PC2', z='PC3')
    else:
        fig = px.scatter(df_pca, x='PC1', y='PC2')
    st.plotly_chart(fig, use_container_width=True)

    st.snow()