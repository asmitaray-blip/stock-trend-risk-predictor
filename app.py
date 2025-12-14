import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Stock Trend Predictor", layout="centered")

st.title("📈 Stock Trend & Risk Predictor")
st.caption("ML-based decision support tool (not financial advice)")

ticker = st.text_input("Enter Stock Ticker", "AAPL")

if st.button("Run Prediction"):
    data = yf.download(ticker, start="2019-01-01")

    if data.empty:
        st.error("Invalid ticker or no data available.")
    else:
        # Fix MultiIndex
        data.columns = data.columns.get_level_values(0)

        # Feature engineering
        data['Return'] = data['Close'].pct_change()
        data['MA5'] = data['Close'].rolling(5).mean()
        data['MA20'] = data['Close'].rolling(20).mean()
        data['Volatility'] = data['Return'].rolling(10).std()
        data['Target'] = np.where(data['Close'].shift(-1) > data['Close'], 1, 0)
        data.dropna(inplace=True)

        X = data[['Return', 'MA5', 'MA20', 'Volatility']]
        y = data['Target']

        # Time-series split
        split = int(0.8 * len(data))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        # Scaling
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Model
        model = LogisticRegression()
        model.fit(X_train, y_train)

        # Prediction
        last_sample = X_test[-1].reshape(1, -1)
        pred = model.predict(last_sample)[0]
        prob = model.predict_proba(last_sample)[0][pred]

        # Risk classification
        vol = data['Volatility'].iloc[-1]
        q33, q66 = data['Volatility'].quantile([0.33, 0.66])
        risk = "Low" if vol < q33 else "Medium" if vol < q66 else "High"

        st.subheader("Prediction Result")
        st.write("📊 **Next-day Trend:**", "Up 📈" if pred == 1 else "Down 📉")
        st.write("🔍 **Confidence:**", f"{prob*100:.2f}%")
        st.write("⚠️ **Risk Level:**", risk)
