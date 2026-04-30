import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from ta.trend import MACD, SMAIndicator, EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

st.set_page_config(page_title="Technical Indicator App", layout="wide")
st.title("📈 Technical Indicator Dashboard")
st.markdown("Fetch live data **or** upload your own CSV file (OHLCV).")

# ---------- Data Source Selection ----------
data_source = st.radio("Data source", ["Yahoo Finance (live)", "Upload CSV file"])

data = None

if data_source == "Yahoo Finance (live)":
    st.sidebar.header("Stock Parameters")
    ticker = st.sidebar.text_input("Ticker Symbol", value="AAPL").upper()
    default_end = datetime.today()
    default_start = default_end - timedelta(days=365)
    start_date = st.sidebar.date_input("Start Date", default_start)
    end_date = st.sidebar.date_input("End Date", default_end)

    @st.cache_data(ttl=3600)
    def load_data_yf(ticker, start, end):
        df = yf.download(ticker, start=start, end=end, progress=False)
        if df.empty:
            return None
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        df.dropna(inplace=True)
        return df

    data = load_data_yf(ticker, start_date, end_date)
    if data is None:
        st.error("No data found. Check ticker or date range.")

else:  # CSV upload
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file, parse_dates=True, index_col=0)
            # Normalize column names
            df_raw.columns = [col.strip().lower() for col in df_raw.columns]
            required = ['open', 'high', 'low', 'close', 'volume']
            if all(col in df_raw.columns for col in required):
                data = df_raw[required].copy()
                data.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                st.success(f"Loaded {len(data)} rows from CSV.")
            else:
                st.error(f"CSV must contain columns: {', '.join(required)} (case insensitive).")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

if data is not None:
    # ---------- Indicator Parameters ----------
    st.sidebar.header("Chart & Indicators")
    chart_type = st.sidebar.radio("Chart Type", ["Candlestick", "Line"])
    indicators = st.sidebar.multiselect(
        "Select indicators",
        ["SMA", "EMA", "Bollinger Bands", "RSI", "MACD"],
        default=["SMA", "RSI"]
    )
    sma_period = st.sidebar.number_input("SMA Period", 5, 200, 20)
    ema_period = st.sidebar.number_input("EMA Period", 5, 200, 20)
    bb_period = st.sidebar.number_input("Bollinger Bands Period", 5, 100, 20)
    bb_std = st.sidebar.slider("BB Std Dev", 1.0, 3.0, 2.0, 0.1)

    # ---------- Compute Indicators ----------
    df = data.copy()
    if "SMA" in indicators:
        df['SMA'] = SMAIndicator(df['Close'], window=sma_period).sma_indicator()
    if "EMA" in indicators:
        df['EMA'] = EMAIndicator(df['Close'], window=ema_period).ema_indicator()
    if "Bollinger Bands" in indicators:
        bb = BollingerBands(df['Close'], window=bb_period, window_dev=bb_std)
        df['BB_upper'] = bb.bollinger_hband()
        df['BB_middle'] = bb.bollinger_mavg()
        df['BB_lower'] = bb.bollinger_lband()
    if "RSI" in indicators:
        df['RSI'] = RSIIndicator(df['Close'], window=14).rsi()
    if "MACD" in indicators:
        macd = MACD(df['Close'], window_slow=26, window_fast=12, window_sign=9)
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_hist'] = macd.macd_diff()

    # ---------- Build Subplots ----------
    rows = 1
    row_heights = [0.6]
    if "RSI" in indicators:
        rows += 1
        row_heights.append(0.2)
    if "MACD" in indicators:
        rows += 1
        row_heights.append(0.2)

    titles = ["Price Chart"]
    if "RSI" in indicators:
        titles.append("RSI (14)")
    if "MACD" in indicators:
        titles.append("MACD")

    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                        vertical_spacing=0.05, row_heights=row_heights,
                        subplot_titles=titles)

    # Price subplot
    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'],
                                     low=df['Low'], close=df['Close'], name="Price"),
                      row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines',
                                 name="Close", line=dict(color='blue')),
                      row=1, col=1)

    # Overlays on price
    if "SMA" in indicators:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA'], mode='lines',
                                 name=f"SMA {sma_period}", line=dict(color='orange')),
                      row=1, col=1)
    if "EMA" in indicators:
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA'], mode='lines',
                                 name=f"EMA {ema_period}", line=dict(color='green')),
                      row=1, col=1)
    if "Bollinger Bands" in indicators:
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_upper'], mode='lines',
                                 name="BB Upper", line=dict(dash='dash', color='gray')),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_middle'], mode='lines',
                                 name="BB Middle", line=dict(dash='dot', color='gray')),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_lower'], mode='lines',
                                 name="BB Lower", line=dict(dash='dash', color='gray')),
                      row=1, col=1)

    # RSI subplot
    if "RSI" in indicators:
        rsi_row = 2 if "RSI" in indicators and "MACD" not in indicators else 2
        fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], mode='lines',
                                 name="RSI", line=dict(color='purple')),
                      row=rsi_row, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=rsi_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=rsi_row, col=1)
        fig.update_yaxes(range=[0, 100], row=rsi_row, col=1)

    # MACD subplot
    if "MACD" in indicators:
        macd_row = rows
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], mode='lines',
                                 name="MACD", line=dict(color='blue')),
                      row=macd_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD_signal'], mode='lines',
                                 name="Signal", line=dict(color='red')),
                      row=macd_row, col=1)
        fig.add_bar(x=df.index, y=df['MACD_hist'], name="Histogram",
                    marker_color='gray', opacity=0.5, row=macd_row, col=1)

    # Layout updates
    fig.update_layout(height=800, xaxis_rangeslider_visible=False,
                      title=f"{ticker if data_source=='Yahoo Finance (live)' else 'Uploaded CSV'} - Technical Indicators")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Price", row=1, col=1)
    if "RSI" in indicators:
        fig.update_yaxes(title_text="RSI", row=2 if "MACD" not in indicators else 2, col=1)
    if "MACD" in indicators:
        fig.update_yaxes(title_text="MACD", row=rows, col=1)

    st.plotly_chart(fig, use_container_width=True)

    # Show raw data
    with st.expander("📋 View raw data"):
        st.dataframe(df.tail(50))

else:
    st.info("Please provide data (Yahoo ticker or CSV upload) to start.")
