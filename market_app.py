import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import datetime

# Page configuration
st.set_page_config(page_title="AI Market Analytics", layout="wide")
st.title("📈 AI-Powered Financial Market Predictive Engine")
st.markdown("---")

# Sidebar
st.sidebar.header("Select Asset Operations")
ticker = st.sidebar.selectbox("Choose Asset/Stock", ['BTC-USD', 'ETH-USD', 'AAPL', 'GOOGL', 'MSFT', 'NVDA'])
days = st.sidebar.slider("Select Historical Data Range (Days)", min_value=30, max_value=365, value=90)

st.write(f"### Live Analytics & AI Forecasting for: **{ticker}**")

# Fetch Data
with st.spinner("Fetching data and running AI Models..."):
    data = yf.download(ticker, period=f"{days}d", interval="1d")

if data.empty:
    st.error("Data fetch nahi ho paya!")
else:
    # Indexing clear karna
    data.columns = [col[0] if isinstance(col, tuple) else col for col in data.columns]
    
    # Tech Indicators via Pandas/NumPy
    data['7-Day MA'] = data['Close'].rolling(window=7).mean()
    data['Daily Return (%)'] = data['Close'].pct_change() * 100

    # ------------------ MACHINE LEARNING LAYER ------------------
    # Data ko numerical format mein badalna machine learning ke liye
    data['Day_Num'] = np.arange(len(data))
    
    X = data[['Day_Num']].values
    y = data['Close'].values

    # Model Initialization and Training
    model = LinearRegression()
    model.fit(X, y)

    # Future Prediction (Agle 5 din)
    future_days = 5
    last_day_num = data['Day_Num'].iloc[-1]
    future_day_nums = np.arange(last_day_num + 1, last_day_num + 1 + future_days).reshape(-1, 1)
    
    future_preds = model.predict(future_day_nums)

    # Future dates generate karna pipeline ke liye
    last_date = data.index[-1]
    future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, future_days + 1)]
    # -------------------------------------------------------------

    # KPI Metrics
    latest_price = float(data['Close'].iloc[-1])
    prev_price = float(data['Close'].iloc[-2])
    price_change = latest_price - prev_price
    ai_next_day_pred = future_preds[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Live Price", f"${latest_price:,.2f}", f"{price_change:+.2f}")
    col2.metric("AI Next-Day Forecast", f"${ai_next_day_pred:,.2f}", f"{(ai_next_day_pred - latest_price):+.2f} vs Close")
    col3.metric("Highest (Period)", f"${float(data['High'].max()):,.2f}")
    col4.metric("Lowest (Period)", f"${float(data['Low'].min()):,.2f}")

    st.markdown("---")

    # Advanced Chart with AI Prediction Line
    st.write("#### 📊 Historical Trends & AI Future 5-Day Forecast")
    
    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Historical Data Plotting
    ax.plot(data.index, data['Close'], label='Actual Close Price', color='#00ffcc', linewidth=2)
    ax.plot(data.index, data['7-Day MA'], label='7-Day Trend Line', color='#ff007f', linestyle='--')
    
    # AI Prediction Data Plotting (Connecting last actual close to future predictions)
    pred_dates = [data.index[-1]] + future_dates
    pred_prices = [latest_price] + list(future_preds)
    ax.plot(pred_dates, pred_prices, label='AI 5-Day Future Forecast', color='#ffff00', linestyle=':', marker='o', linewidth=2)
    
    # Cyberpunk Theme Styling
    ax.set_facecolor('#1e1e24')
    fig.patch.set_facecolor('#1e1e24')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    
    plt.legend(facecolor='#1e1e24', labelcolor='white')
    st.pyplot(fig)

    st.markdown("---")
    
    # Forecast Breakdown
    st.write("🔮 **AI Prediction Breakdown (Next 5 Days):**")
    forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted Price': future_preds})
    forecast_df.set_index('Date', inplace=True)
    st.dataframe(forecast_df.style.format("${:.2f}"))