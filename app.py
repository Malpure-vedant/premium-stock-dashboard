import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go
import plotly.express as px
import time

# ----------------------------- UI CONFIG -----------------------------
st.set_page_config(page_title="Premium Stock Dashboard", layout="wide")

st.markdown("""
<style>
.stApp {
    background: #0d1117;
    color: white;
}
.metric-label, .metric-value {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

st.title("💹 Premium TradingView-Level Stock Analysis Dashboard")

# ----------------------------- USER INPUT -----------------------------
col1, col2 = st.columns(2)

with col1:
    ticker = st.text_input("Enter Stock Symbol", "AAPL")

with col2:
    compare_list = st.text_input("Compare with (comma separated)", "TSLA, MSFT")

compare_list = [x.strip().upper() for x in compare_list.split(",")]

refresh_live = st.checkbox("🔄 Enable Live Price Ticker (auto-refresh every 5 sec)")

# ----------------------------- LIVE TICKER (SAFE) -----------------------------
if refresh_live:
    st.subheader("📡 Live Price Ticker")
    placeholder = st.empty()

    for _ in range(10):
        live_data = yf.download(ticker, period="1d", interval="1m")

        if live_data is None or live_data.empty:
            placeholder.warning("⚠ No live data available right now.")
        elif "Close" not in live_data.columns:
            placeholder.warning("⚠ Live data not supported for this stock.")
        else:
            try:
                last_price = live_data["Close"].iloc[-1]
                placeholder.metric(
                    label=f"Current Price of {ticker}",
                    value=f"${round(last_price, 2)}"
                )
            except:
                placeholder.warning("⚠ Unable to fetch live price.")

        time.sleep(5)

# ----------------------------- FETCH MAIN DATA -----------------------------
data = yf.download(ticker, period="1y")

if data.empty:
    st.error("Invalid stock symbol or no data found.")
    st.stop()

# Fix MultiIndex
if isinstance(data.columns, pd.MultiIndex):
    data.columns = [c[0] for c in data.columns]

# Standardize column names
column_map = {}
for col in data.columns:
    name = col.lower()
    if "open" in name: column_map[col] = "Open"
    elif "high" in name: column_map[col] = "High"
    elif "low" in name: column_map[col] = "Low"
    elif name == "close": column_map[col] = "Close"
    elif "adj" in name: column_map[col] = "Adj Close"
    elif "volume" in name: column_map[col] = "Volume"

data.rename(columns=column_map, inplace=True)
required = ["Open", "High", "Low", "Close", "Volume"]
data = data[[c for c in required if c in data.columns]]

# ----------------------------- INDICATORS -----------------------------
# RSI
delta = data['Close'].diff()
gain = delta.where(delta > 0, 0).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss
data['RSI'] = 100 - (100 / (1 + rs))

# MACD
data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
data['MACD'] = data['EMA12'] - data['EMA26']
data['Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

# Bollinger Bands
data['MA20'] = data['Close'].rolling(20).mean()
data['BB_up'] = data['MA20'] + 2 * data['Close'].rolling(20).std()
data['BB_down'] = data['MA20'] - 2 * data['Close'].rolling(20).std()

# SMA Buy/Sell
data['SMA20'] = data['Close'].rolling(20).mean()
data['SMA50'] = data['Close'].rolling(50).mean()

# ----------------------------- CANDLESTICK + VOLUME -----------------------------
st.subheader("📊 Candlestick + Volume Chart")

fig = go.Figure()

# Candle
fig.add_trace(go.Candlestick(
    x=data.index,
    open=data['Open'], high=data['High'],
    low=data['Low'], close=data['Close'],
    name="Candlestick"
))

# Volume
fig.add_trace(go.Bar(
    x=data.index,
    y=data["Volume"],
    name="Volume",
    marker_color="#636EFA",
    opacity=0.4,
    yaxis="y2"
))

fig.update_layout(
    template="plotly_dark",
    height=600,
    yaxis=dict(title="Price"),
    yaxis2=dict(title="Volume", overlaying="y", side="right")
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------------- RSI -----------------------------
st.subheader("📈 RSI Indicator")
fig_rsi = px.line(data['RSI'], title="RSI", template="plotly_dark")
st.plotly_chart(fig_rsi, use_container_width=True)

# ----------------------------- MACD -----------------------------
st.subheader("📉 MACD Indicator")
fig_macd = go.Figure()
fig_macd.add_trace(go.Scatter(x=data.index, y=data['MACD'], name="MACD"))
fig_macd.add_trace(go.Scatter(x=data.index, y=data['Signal'], name="Signal"))
fig_macd.update_layout(template="plotly_dark")
st.plotly_chart(fig_macd, use_container_width=True)

# ----------------------------- BOLLINGER BANDS -----------------------------
st.subheader("📊 Bollinger Bands")
fig_bb = go.Figure()
fig_bb.add_trace(go.Scatter(x=data.index, y=data['Close'], name="Close"))
fig_bb.add_trace(go.Scatter(x=data.index, y=data['BB_up'], name="Upper Band"))
fig_bb.add_trace(go.Scatter(x=data.index, y=data['BB_down'], name="Lower Band"))
fig_bb.update_layout(template="plotly_dark")
st.plotly_chart(fig_bb, use_container_width=True)

# ----------------------------- BUY / SELL SIGNAL -----------------------------
st.subheader("📌 Buy / Sell Signal (SMA Strategy)")
if data['SMA20'].iloc[-1] > data['SMA50'].iloc[-1]:
    st.success("🟢 BUY SIGNAL — Trend is UP")
else:
    st.error("🔴 SELL SIGNAL — Trend is DOWN")

# ----------------------------- 7-DAY PREDICTION -----------------------------
st.subheader("🔮 7-Day Future Price Prediction")

df = data.reset_index()
df['Days'] = np.arange(len(df))

model = LinearRegression()
model.fit(df[['Days']], df['Close'])

future_days = np.arange(len(df), len(df) + 7)
future_pred = model.predict(future_days.reshape(-1, 1))

pred_df = pd.DataFrame({
    "Day": pd.date_range(start=df['Date'].iloc[-1], periods=7, freq='D'),
    "Predicted Price": future_pred
})

st.dataframe(pred_df)

fig_pred = px.line(pred_df, x="Day", y="Predicted Price", template="plotly_dark")
st.plotly_chart(fig_pred, use_container_width=True)

# ----------------------------- MULTI-STOCK COMPARISON (SAFE VERSION) -----------------------------
st.subheader("📈 Multi-Stock Performance Comparison")

compare_data = {}

for cmp in compare_list:
    try:
        temp = yf.download(cmp, period="1y")

        if temp.empty:
            continue

        if isinstance(temp.columns, pd.MultiIndex):
            temp.columns = [c[0] for c in temp.columns]

        if "Close" not in temp.columns:
            continue

        compare_data[cmp] = temp["Close"]
    except:
        pass

if not compare_data:
    st.warning("⚠ No valid comparison symbols found.")
else:
    compare_df = pd.DataFrame(compare_data)
    st.line_chart(compare_df)
