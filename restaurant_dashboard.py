import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import plotly.figure_factory as ff
from prophet import Prophet
import io

# Page config
st.set_page_config(page_title="Restaurant Analytics Platform", layout="wide", initial_sidebar_state="expanded")
st.title("🍽️ Restaurant Analytics & Forecasting Platform")
st.markdown("---")

## SIDEBAR: Google Sheets Input
st.sidebar.header("📊 Data Source")
sheet_url = st.sidebar.text_input("Google Sheets URL", value="https://docs.google.com/spreadsheets/d/18INCpIytaYX9BSZRB5RisUj5EJb9CXkG/edit?gid=984125391#gid=984125391")
gid = st.sidebar.text_input("Sheet GID (optional)", value="984125391")

if st.sidebar.button("🔄 Load Data", type="primary"):
    with st.spinner("Fetching data from Google Sheets..."):
        try:
            # Convert sharing link to export link
            export_url = sheet_url.replace("/edit", "/export?format=csv")
            if gid:
                export_url += f"&gid={gid}"
            
            @st.cache_data(ttl=300)  # Cache for 5 mins
            def load_sheet(url):
                return pd.read_csv(url)
            
            df = load_sheet(export_url)
            st.session_state.df = df
            st.sidebar.success("✅ Data loaded!")
            st.sidebar.metric("Rows", len(df))
            st.sidebar.metric("Columns", len(df.columns))
            
        except Exception as e:
            st.sidebar.error(f"❌ Error: {str(e)}")
            st.sidebar.info("💡 Make sheet publicly accessible or use CSV export link")

# Load data if available
if 'df' not in st.session_state:
    st.info("👆 Enter Google Sheets URL and click 'Load Data' in sidebar")
    st.stop()

df = st.session_state.df.copy()

# Data preprocessing
@st.cache_data
def preprocess_data(df):
    # Auto-detect datetime columns
    date_cols = df.select_dtypes(include=['object']).columns[df.select_dtypes(include=['object']).apply(lambda x: pd.to_datetime(x, errors='coerce').notna().sum() > len(x)*0.8)]
    
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Find numeric columns for orders/revenue
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        df['orders'] = df[num_cols[0]]
        if len(num_cols) > 1:
            df['revenue'] = df[num_cols[1]]
    
    df['date'] = pd.to_datetime(df.iloc[:, 0], errors='coerce').dt.date
    df['hour'] = pd.to_datetime(df.iloc[:, 0], errors='coerce').dt.hour
    df['day_of_week'] = pd.to_datetime(df.iloc[:, 0], errors='coerce').dt.day_name()
    
    return df.dropna(subset=['date'])

df = preprocess_data(df)

## FILTERS
col1, col2, col3 = st.columns(3)
date_range = st.date_input("Date Range", [df['date'].min(), df['date'].max()], key="date_range")
hour_range = st.slider("Hour Range", 0, 23, (6, 22), key="hour_range")

filtered_df = df[
    (df['date'] >= pd.to_datetime(date_range[0])) & 
    (df['date'] <= pd.to_datetime(date_range[1])) &
    (df['hour'] >= hour_range[0]) & 
    (df['hour'] <= hour_range[1])
].copy()

st.markdown("---")

## 1. INTERACTIVE HEATMAPS WITH DRILL-DOWN
st.header("📈 Interactive Heatmaps")
tab1, tab2 = st.tabs(["🧾 Orders", "💰 Revenue"])

with tab1:
    heatmap_data = filtered_df.groupby(['date', 'hour'])['orders'].sum().reset_index()
    fig_orders = px.density_heatmap(
        heatmap_data, x='hour', y='date', z='orders',
        color_continuous_scale='Viridis',
        title="Orders Heatmap: Click cells for insights",
        labels={'orders': 'Total Orders'}
    )
    fig_orders.update_layout(height=600)
    st.plotly_chart(fig_orders, use_container_width=True)

with tab2:
    heatmap_data_rev = filtered_df.groupby(['date', 'hour'])['revenue'].sum().reset_index()
    fig_revenue = px.density_heatmap(
        heatmap_data_rev, x='hour', y='date', z='revenue',
        color_continuous_scale='Reds',
        title="Revenue Heatmap: Click cells for insights",
        labels={'revenue': 'Total Revenue'}
    )
    fig_revenue.update_layout(height=600)
    st.plotly_chart(fig_revenue, use_container_width=True)

# DRILL-DOWN POPUP
st.subheader("🔍 Click Insights (Simulated)")
if 'selected_cell' not in st.session_state:
    st.session_state.selected_cell = None

col1, col2 = st.columns([1, 3])
with col1:
    if st.button("🎯 Show Peak Hour Insights"):
        peak_hour = filtered_df.loc[filtered_df['orders'].idxmax(), 'hour']
        st.session_state.selected_cell = peak_hour

if st.session_state.selected_cell is not None:
    with st.expander(f"📊 Insights for Hour {st.session_state.selected_cell}:00", expanded=True):
        peak_data = filtered_df[filtered_df['hour'] == st.session_state.selected_cell]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Peak Orders", f"{peak_data['orders'].sum():,.0f}")
        col2.metric("Peak Revenue", f"₹{peak_data['revenue'].sum():,.0f}")
        col3.metric("Avg Order Value", f"₹{peak_data['revenue'].sum()/peak_data['orders'].sum():.0f}")
        col4.metric("Orders Count", len(peak_data))
        
        st.dataframe(peak_data.head(10))

## 2. GROWTH METRICS (DoD, WoW, MoM)
st.header("📊 Growth Metrics")
daily_metrics = filtered_df.groupby('date').agg({
    'orders': 'sum', 
    'revenue': 'sum'
}).reset_index()

# Day on Day
daily_metrics['dod_orders'] = daily_metrics['orders'].pct_change() * 100
daily_metrics['dod_revenue'] = daily_metrics['revenue'].pct_change() * 100

# Week on Week
weekly_metrics = daily_metrics.set_index('date').resample('W').sum()
weekly_metrics['wow_orders'] = weekly_metrics['orders'].pct_change() * 100
weekly_metrics['wow_revenue'] = weekly_metrics['revenue'].pct_change() * 100

# Month on Month
monthly_metrics = daily_metrics.set_index('date').resample('M').sum()
monthly_metrics['mom_orders'] = monthly_metrics['orders'].pct_change() * 100
monthly_metrics['mom_revenue'] = monthly_metrics['revenue'].pct_change() * 100

col1, col2, col3 = st.columns(3)
col1.metric("Avg DoD Growth", f"{daily_metrics['dod_orders'].mean():.1f}%")
col2.metric("Avg WoW Growth", f"{weekly_metrics['wow_orders'].mean():.1f}%")
col3.metric("Avg MoM Growth", f"{monthly_metrics['mom_orders'].mean():.1f}%")

# Growth Trends Chart
fig_growth = make_subplots(rows=2, cols=2, 
                          subplot_titles=('DoD Orders', 'DoD Revenue', 'WoW Orders', 'WoW Revenue'),
                          specs=[[{"secondary_y": False}, {"secondary_y": False}],
                                 [{"secondary_y": False}, {"secondary_y": False}]])

fig_growth.add_trace(go.Scatter(x=daily_metrics['date'], y=daily_metrics['dod_orders'], 
                               name='DoD Orders', line=dict(color='blue')), row=1, col=1)
fig_growth.add_trace(go.Scatter(x=daily_metrics['date'], y=daily_metrics['dod_revenue'], 
                               name='DoD Revenue', line=dict(color='red')), row=1, col=2)
fig_growth.add_trace(go.Scatter(x=weekly_metrics.index, y=weekly_metrics['wow_orders'], 
                               name='WoW Orders', line=dict(color='green')), row=2, col=1)
fig_growth.add_trace(go.Scatter(x=weekly_metrics.index, y=weekly_metrics['wow_revenue'], 
                               name='WoW Revenue', line=dict(color='orange')), row=2, col=2)

fig_growth.update_layout(height=600, title_text="Growth Trends")
st.plotly_chart(fig_growth, use_container_width=True)

## 3. FORECASTING
st.header("🔮 Sales Forecasting")
if st.button("Generate 30-Day Forecast", key="forecast"):
    with st.spinner("Training Prophet model..."):
        prophet_df = daily_metrics[['date', 'orders']].rename(columns={'date': 'ds', 'orders': 'y'})
        prophet_df = prophet_df.dropna()
        
        m = Prophet(daily_seasonality=True, weekly_seasonality=True)
        m.fit(prophet_df)
        
        future = m.make_future_dataframe(periods=30)
        forecast = m.predict(future)
        
        st.session_state.forecast = forecast
        st.session_state.model = m
        st.session_state.prophet_df = prophet_df
        st.success("✅ Forecast generated!")

if 'forecast' in st.session_state:
    forecast = st.session_state.forecast
    fig_forecast = st.session_state.model.plot(forecast)
    st.plotly_chart(fig_forecast, use_container_width=True)
    
    # Actuals vs Predictions
    st.subheader("Actuals vs Predictions")
    comp_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(60).merge(
        st.session_state.prophet_df.tail(30), left_on='ds', right_on='ds', how='left')
    
    fig_comp = px.line(comp_df, x='ds', y=['y', 'yhat'], 
                      title="Actual vs Predicted Orders",
                      labels={'value': 'Orders', 'ds': 'Date'})
    fig_comp.add_hline(y=comp_df['yhat'].mean(), line_dash="dash", line_color="red")
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.caption("🔵 Actual | 🟠 Predicted | 🔴 Mean Forecast")

## 4. KPI SUMMARY
st.header("📋 Executive Summary")
col1, col2, col3, col4 = st.columns(4)
total_orders = filtered_df['orders'].sum()
total_revenue = filtered_df['revenue'].sum()
avg_order_value = total_revenue / total_orders if total_orders > 0 else 0
peak_hour = filtered_df.groupby('hour')['orders'].sum().idxmax()

col1.metric("Total Orders", f"{total_orders:,.0f}", delta=f"{daily_metrics['dod_orders'].iloc[-1]:.1f}%")
col2.metric("Total Revenue", f"₹{total_revenue:,.0f}", delta=f"{daily_metrics['dod_revenue'].iloc[-1]:.1f}%")
col3.metric("Avg Order Value", f"₹{avg_order_value:.0f}")
col4.metric("Peak Hour", f"{peak_hour}:00")

st.markdown("---")
st.markdown("**Deploy Instructions:**")
st.markdown("""
1. `pip install streamlit pandas plotly prophet numpy`
2. `streamlit run restaurant_dashboard.py`
3. Deploy free on Streamlit Cloud/Hugging Face Spaces
4. Make Google Sheet publicly viewable for auto-fetching
""")
