import streamlit as st
import numpy as np
import pickle
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Startup Profit Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling with background
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, rgba(30, 60, 114, 0.95), rgba(42, 82, 152, 0.95)),
                    url('https://images.unsplash.com/photo-1559136555-9303baea8ebd?w=1600') center/cover fixed;
        font-family: 'Poppins', sans-serif;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .main-header p {
        font-size: 1.2rem;
        margin-top: 0.5rem;
        opacity: 0.95;
    }
    
    /* Card styling */
    .info-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        margin-bottom: 1.5rem;
        border-left: 5px solid #667eea;
        color: #2c3e50;
    }
    
    .info-card h3 {
        color: #667eea;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    
    .info-card p, .info-card ul, .info-card li {
        color: #2c3e50;
        font-size: 1rem;
        line-height: 1.6;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        transition: transform 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 10px;
        width: 100%;
        transition: all 0.3s;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Input field styling */
    .stNumberInput>div>div>input {
        background: rgba(255, 255, 255, 0.95);
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 0.75rem;
        font-size: 1rem;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
    }
    
    /* Success message */
    .success-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin: 2rem 0;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = pickle.load(open('startup_model.pkl', 'rb'))
        return model
    except FileNotFoundError:
        st.error("⚠️ Model file not found. Please ensure 'startup_model.pkl' is in the same directory.")
        return None

model = load_model()

# Header
st.markdown("""
    <div class="main-header">
        <h1>🚀 Startup Profit Predictor</h1>
        <p>AI-Powered Financial Forecasting for Indian Startups</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar for additional features
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
    st.title("📊 Dashboard")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["🎯 Predict Profit", "📈 Batch Analysis", "ℹ️ About", "💡 Tips"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### 🔧 Quick Actions")
    
    if st.button("🔄 Reset All Fields"):
        st.rerun()
    
    if st.button("📥 Download Sample Data"):
        sample_data = pd.DataFrame({
            'R&D Spend': [165000, 162000, 153000],
            'Administration': [136000, 152000, 101000],
            'Marketing': [471000, 443000, 407000],
            'Profit': [192000, 191000, 182000]
        })
        csv = sample_data.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="sample_startup_data.csv",
            mime="text/csv"
        )
    
    st.markdown("---")
    st.markdown(f"**Last Updated:** {datetime.now().strftime('%d %b %Y')}")

# Main content based on page selection
if page == "🎯 Predict Profit":
    
    # Information cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="info-card">
                <h3>💰 R&D Spend</h3>
                <p>Investment in Research & Development drives innovation</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-card">
                <h3>🏢 Administration</h3>
                <p>Operational costs for running the business</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="info-card">
                <h3>📢 Marketing</h3>
                <p>Budget allocated for customer acquisition</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Input section
    st.markdown("### 📝 Enter Startup Financial Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        rd = st.number_input(
            "💰 R&D Spend (₹)",
            min_value=0.0,
            max_value=500000000.0,
            value=150000.0,
            step=10000.0,
            help="Enter the amount spent on Research & Development"
        )
    
    with col2:
        admin = st.number_input(
            "🏢 Administration Spend (₹)",
            min_value=0.0,
            max_value=500000000.0,
            value=120000.0,
            step=10000.0,
            help="Enter administrative and operational costs"
        )
    
    with col3:
        marketing = st.number_input(
            "📢 Marketing Spend (₹)",
            min_value=0.0,
            max_value=500000000.0,
            value=400000.0,
            step=10000.0,
            help="Enter marketing and advertising budget"
        )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Prediction buttons
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        predict_button = st.button("🎯 Predict Profit", use_container_width=True)
    
    with col2:
        analyze_button = st.button("📊 Detailed Analysis", use_container_width=True)
    
    with col3:
        compare_button = st.button("⚖️ Compare Scenarios", use_container_width=True)
    
    # Prediction logic
    if predict_button and model:
        input_data = np.array([[rd, admin, marketing]])
        result = model.predict(input_data)
        
        st.markdown(f"""
            <div class="success-box">
                💰 Estimated Profit: ₹{result[0]:,.2f}
            </div>
        """, unsafe_allow_html=True)
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        
        total_spend = rd + admin + marketing
        roi = (result[0] / total_spend * 100) if total_spend > 0 else 0
        
        with col1:
            st.metric("Total Investment", f"₹{total_spend:,.0f}", delta=None)
        
        with col2:
            st.metric("Predicted Profit", f"₹{result[0]:,.0f}", delta=f"{roi:.1f}% ROI")
        
        with col3:
            st.metric("R&D Contribution", f"{(rd/total_spend*100):.1f}%", delta=None)
        
        with col4:
            st.metric("Marketing Impact", f"{(marketing/total_spend*100):.1f}%", delta=None)
    
    # Detailed Analysis
    if analyze_button and model:
        input_data = np.array([[rd, admin, marketing]])
        result = model.predict(input_data)
        
        st.markdown("### 📊 Detailed Financial Analysis")
        
        # Create visualization
        fig = go.Figure(data=[
            go.Bar(name='Expenditure', x=['R&D', 'Admin', 'Marketing'], 
                   y=[rd, admin, marketing], marker_color='#667eea'),
            go.Bar(name='Predicted Profit', x=['Profit'], 
                   y=[result[0]], marker_color='#38ef7d')
        ])
        
        fig.update_layout(
            title='Investment vs Predicted Profit',
            barmode='group',
            height=400,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Pie chart for spend distribution
        fig_pie = px.pie(
            values=[rd, admin, marketing],
            names=['R&D', 'Administration', 'Marketing'],
            title='Spend Distribution',
            color_discrete_sequence=['#667eea', '#764ba2', '#f093fb']
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Compare Scenarios
    if compare_button and model:
        st.markdown("### ⚖️ Scenario Comparison")
        
        scenarios = {
            'Current': [rd, admin, marketing],
            'Conservative (-20%)': [rd*0.8, admin*0.8, marketing*0.8],
            'Aggressive (+20%)': [rd*1.2, admin*1.2, marketing*1.2],
            'R&D Focus': [rd*1.5, admin*0.8, marketing*0.8]
        }
        
        results = {}
        for name, values in scenarios.items():
            pred = model.predict(np.array([values]))
            results[name] = pred[0]
        
        # Create comparison chart
        fig = go.Figure(data=[
            go.Bar(x=list(results.keys()), y=list(results.values()),
                   marker_color=['#667eea', '#f093fb', '#38ef7d', '#ffa500'])
        ])
        
        fig.update_layout(
            title='Profit Comparison Across Scenarios',
            xaxis_title='Scenario',
            yaxis_title='Predicted Profit (₹)',
            height=400,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display comparison table
        comparison_df = pd.DataFrame({
            'Scenario': list(results.keys()),
            'Predicted Profit (₹)': [f"₹{v:,.2f}" for v in results.values()]
        })
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

elif page == "📈 Batch Analysis":
    st.markdown("### 📈 Batch Prediction Analysis")
    st.write("Upload a CSV file with multiple startups for batch prediction")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("**Uploaded Data:**")
        st.dataframe(df.head())
        
        if st.button("🚀 Run Batch Prediction"):
            if model and all(col in df.columns for col in ['R&D Spend', 'Administration', 'Marketing']):
                predictions = model.predict(df[['R&D Spend', 'Administration', 'Marketing']])
                df['Predicted Profit'] = predictions
                
                st.success("✅ Predictions completed!")
                st.dataframe(df)
                
                # Download results
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

elif page == "ℹ️ About":
    st.markdown("### ℹ️ About This Application")
    
    st.markdown("""
    <div class="info-card">
        <h3>🎯 Purpose</h3>
        <p>This application uses machine learning to predict startup profitability based on three key financial metrics:
        R&D spending, administrative costs, and marketing budget.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card">
        <h3>🤖 Technology</h3>
        <ul>
            <li><strong>Machine Learning Model:</strong> Multiple Linear Regression</li>
            <li><strong>Framework:</strong> Streamlit</li>
            <li><strong>Visualization:</strong> Plotly</li>
            <li><strong>Data Processing:</strong> NumPy, Pandas</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card">
        <h3>📊 Features</h3>
        <ul>
            <li>✅ Real-time profit prediction</li>
            <li>✅ Detailed financial analysis</li>
            <li>✅ Scenario comparison</li>
            <li>✅ Batch processing capability</li>
            <li>✅ Interactive visualizations</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

elif page == "💡 Tips":
    st.markdown("### 💡 Tips for Accurate Predictions")
    
    tips = [
        {
            "icon": "🎯",
            "title": "R&D Investment",
            "content": "Higher R&D spending typically correlates with innovation and long-term profitability. Consider investing 15-25% of your budget in R&D."
        },
        {
            "icon": "💼",
            "title": "Administrative Efficiency",
            "content": "Keep administrative costs lean. Aim for 10-15% of total budget. Excessive admin spending can reduce profitability."
        },
        {
            "icon": "📢",
            "title": "Marketing ROI",
            "content": "Marketing should drive revenue. Track customer acquisition cost (CAC) and ensure marketing spend generates positive ROI."
        },
        {
            "icon": "⚖️",
            "title": "Balance is Key",
            "content": "Maintain a balanced portfolio. Over-investing in one area while neglecting others can impact overall profitability."
        },
        {
            "icon": "📊",
            "title": "Data Quality",
            "content": "Ensure your input data is accurate and reflects actual spending. The model's accuracy depends on quality inputs."
        }
    ]
    
    for tip in tips:
        st.markdown(f"""
        <div class="info-card">
            <h3>{tip['icon']} {tip['title']}</h3>
            <p>{tip['content']}</p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: white; padding: 1rem;'>
        <p>Made with ❤️ using Streamlit | © 2025 Startup Profit Predictor</p>
    </div>
""", unsafe_allow_html=True)