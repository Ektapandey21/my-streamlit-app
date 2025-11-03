import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ----------------- Streamlit Setup -----------------
st.set_page_config(page_title="Dynamic Stock Dashboard", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container { padding-top: 1rem; padding-bottom: 0rem; }
h2, h3, h4 { text-align: center; }
</style>
""", unsafe_allow_html=True)

# ----------------- Data Loading -----------------
@st.cache_data(ttl=3600)
def load_data(ticker, start_date, end_date, interval):
    try:
        data = yf.download(ticker, start=start_date, end=end_date, interval=interval, progress=False)

        if data.empty:
            st.error(f"No data found for {ticker}. Check symbol/date range.")
            return None

        # --- FIX: Flatten multi-level columns if they exist ---
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [col[0] for col in data.columns]  # keep only first level

        return data

    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None


# ----------------- Indicators Calculation -----------------
def calculate_indicators(df):
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()

    # Bollinger Bands
    window = 20
    std_dev = 2
    rolling_std = df['Close'].rolling(window).std()
    df['BB_MA'] = df['Close'].rolling(window).mean()
    df['BB_Upper'] = df['BB_MA'] + (rolling_std * std_dev)
    df['BB_Lower'] = df['BB_MA'] - (rolling_std * std_dev)

    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # ✅ Aliases for charts
    df['SMA_50'] = df['MA50']
    df['SMA_200'] = df['MA200']
    df['MACD Histogram'] = df['MACD'] - df['Signal']
    df['MACD Signal'] = df['Signal']

    # 30-day rolling volatility (standard deviation of returns)
    df['Returns'] = df['Close'].pct_change()
    df['Daily_Return'] = df['Returns']
    df['Volatility_30D'] = df['Returns'].rolling(window=30).std() * (252**0.5)

        # ✅ Volatility (30-day)
    df['Returns'] = df['Close'].pct_change()
    df['Daily_Return'] = df['Returns']
    df['Volatility_30D'] = df['Returns'].rolling(window=30).std() * (252**0.5)

    # ✅ Cumulative Return
    df['Cumulative_Return'] = (1 + df['Returns']).cumprod()


    return df
# ----------------- Visualization Functions -----------------
def plot_price_and_mas(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'],
        low=df['Low'], close=df['Close'],
        name='Candlestick', increasing_line_color='#10b981', decreasing_line_color='#ef4444'))
    fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], line=dict(color='#3b82f6', width=1), name='SMA 50'))
    fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], line=dict(color='#f97316', width=2), name='SMA 200'))
    fig.update_layout(title=f'{ticker} Candlestick & MAs', height=350, xaxis_rangeslider_visible=False, template="plotly_dark")
    return fig

def plot_ma_crossover(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], fill='tozeroy', line=dict(color='#3b82f6', width=2), name='SMA 50'))
    fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], fill='tonexty', line=dict(color='#f97316', width=2), name='SMA 200'))
    fig.update_layout(title=f'{ticker} SMA 50 vs SMA 200', height=300, template="plotly_dark")
    return fig

def plot_bollinger_bands(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['BB_Upper'], line=dict(color='#f97316', width=1), name='Upper Band'))
    fig.add_trace(go.Scatter(x=df.index, y=df['BB_MA'], line=dict(color='#3b82f6', width=2), name='20-day MA'))
    fig.add_trace(go.Scatter(x=df.index, y=df['BB_Lower'], fill='tonexty', line=dict(color='#f97316', width=1),
                             fillcolor='rgba(249, 115, 22, 0.1)', name='Lower Band'))
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], line=dict(color='white', width=1), name='Close'))
    fig.update_layout(title=f'{ticker} Bollinger Bands', height=300, template="plotly_dark")
    return fig

def plot_volatility(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Volatility_30D'], mode='lines', line=dict(color='#fde047', shape='spline', width=3)))
    fig.update_layout(title=f'{ticker} 30-Day Volatility', height=300, template="plotly_dark")
    return fig

def plot_rsi_gauge(df, ticker):
    latest_rsi = df['RSI'].iloc[-1]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=latest_rsi,
        title={'text': f"{ticker} RSI"},
        gauge={'axis': {'range': [0, 100]},
               'bar': {'color': "#06b6d4"},
               'steps': [{'range': [0, 30], 'color': '#10b981'},
                         {'range': [30, 70], 'color': '#1e293b'},
                         {'range': [70, 100], 'color': '#ef4444'}]}))
    fig.update_layout(height=300, template="plotly_dark")
    return fig

def plot_macd(df, ticker):
    fig = make_subplots(specs=[[{"secondary_y": False}]])
    hist_colors = ['#10b981' if val >= 0 else '#ef4444' for val in df['MACD Histogram']]
    fig.add_trace(go.Bar(x=df.index, y=df['MACD Histogram'], marker_color=hist_colors, name='Histogram'))
    fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], line=dict(color='#f97316', width=2), name='MACD'))
    fig.add_trace(go.Scatter(x=df.index, y=df['MACD Signal'], line=dict(color='#a855f7', width=1), name='Signal'))
    fig.update_layout(title=f'{ticker} MACD Indicator', height=300, template="plotly_dark")
    return fig

def plot_daily_returns_box(df, ticker):
    daily_returns = df['Daily_Return'].dropna()
    fig = go.Figure()
    fig.add_trace(go.Box(y=daily_returns, boxpoints='all', jitter=0.4, fillcolor='rgba(99,102,241,0.3)',
                         line_color='#6366f1', marker_color='#f87171', name='Daily Returns'))
    fig.update_layout(title=f'{ticker} Daily Returns (Spread)', height=300, template="plotly_dark")
    return fig

def plot_cumulative_area(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Cumulative_Return'], fill='tozeroy',
                             line=dict(color='#a78bfa', width=2), name='Cumulative Return'))
    fig.update_layout(title=f'{ticker} Total Growth Over Time', height=300, template="plotly_dark")
    return fig

# ----------------- Main App -----------------
def main():
    st.title("📈 Dynamic Stock Market Dashboard")
    st.markdown("---")

    st.sidebar.header("Parameters")
    #default_ticker = 'AAPL'
    default_ticker = 'GOOG'
    ticker = st.sidebar.text_input(
        "Enter Ticker Symbol (e.g., GOOG, AAPL, MSFT)", 
        default_ticker
    ).upper()
    ticker = st.sidebar.text_input("Ticker Symbol", default_ticker).upper()
    today = pd.Timestamp.now().date()
    start_date = st.sidebar.date_input("Start Date", today - pd.DateOffset(years=2))
    end_date = st.sidebar.date_input("End Date", today)
    interval = st.sidebar.selectbox("Interval", ['1d', '1wk', '1mo'], index=0)

    if start_date >= end_date:
        st.sidebar.error("End date must be after start date.")
        return

    with st.spinner("Fetching and processing data..."):
        df = load_data(ticker, start_date, end_date, interval)
        df = calculate_indicators(df)

    if df is None or df.empty:
        st.warning("No valid data to display.")
        return

    st.success("Data loaded successfully!")

    latest_data = df.iloc[-1]
    last_price = float(latest_data['Close'])
    prev_price = float(df.iloc[-2]['Close']) if len(df) > 1 else last_price
    price_change = last_price - prev_price
    percent_change = (price_change / prev_price) * 100 if prev_price != 0 else 0

    color = 'green' if price_change >= 0 else 'red'
    trend_icon = '▲' if price_change >= 0 else '▼'

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"### Current Price")
        st.markdown(f"<h1 style='color:{color};'>${last_price:,.2f} {trend_icon}</h1>", unsafe_allow_html=True)
    with col2:
        st.metric("Change", f"{price_change:+.2f}", f"{percent_change:+.2f}%")
    with col3:
        st.metric("High / Low", f"${latest_data['High']:.2f}", f"Low: ${latest_data['Low']:.2f}", delta_color="off")
    with col4:
        st.metric("Volume", f"{int(latest_data['Volume']):,}", "Trading Volume", delta_color="off")

    st.markdown("---")

    # ---------- Dashboard Layout (8 Charts Compact 2x4 Grid) ----------
    st.markdown("<h4 style='text-align:center;'>📊 Full Technical Dashboard View</h4>", unsafe_allow_html=True)

    row1 = st.columns(4)
    with row1[0]: st.plotly_chart(plot_price_and_mas(df, ticker).update_layout(height=230), use_container_width=True)
    with row1[1]: st.plotly_chart(plot_ma_crossover(df, ticker).update_layout(height=230), use_container_width=True)
    with row1[2]: st.plotly_chart(plot_bollinger_bands(df, ticker).update_layout(height=230), use_container_width=True)
    with row1[3]: st.plotly_chart(plot_volatility(df, ticker).update_layout(height=230), use_container_width=True)

    row2 = st.columns(4)
    with row2[0]: st.plotly_chart(plot_rsi_gauge(df, ticker).update_layout(height=230), use_container_width=True)
    with row2[1]: st.plotly_chart(plot_macd(df, ticker).update_layout(height=230), use_container_width=True)
    with row2[2]: st.plotly_chart(plot_daily_returns_box(df, ticker).update_layout(height=230), use_container_width=True)
    with row2[3]: st.plotly_chart(plot_cumulative_area(df, ticker).update_layout(height=230), use_container_width=True)


# Run App
if __name__ == "__main__":
    main()
