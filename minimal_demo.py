"""
Minimal Parkinson's Detection Demo
Works with your existing environment without dependency conflicts
"""

import streamlit as st
import pandas as pd
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Parkinson's Detection Demo",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .prediction-box h3 {
        color: #2c3e50 !important;
        font-size: 1.5rem;
        margin-bottom: 1rem;
    }
    .prediction-box p {
        color: #2c3e50 !important;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
    }
    .confidence-high { color: #27ae60 !important; font-weight: bold; }
    .confidence-medium { color: #f39c12 !important; font-weight: bold; }
    .confidence-low { color: #e74c3c !important; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and analyze the Parkinson's dataset"""
    try:
        df = pd.read_csv('parkinsons1.csv')
        
        # Basic statistics
        stats = {
            'total_samples': len(df),
            'parkinson_cases': len(df[df['status'] == 1]),
            'healthy_cases': len(df[df['status'] == 0]),
            'features': len(df.columns) - 2  # Excluding name and status
        }
        
        return df, stats
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None

def simple_parkinson_risk_calculator(features):
    """
    Simple risk calculator based on feature analysis
    This is a simplified heuristic approach
    """
    # Extract key features
    mdvp_fo = features.get('MDVP:Fo(Hz)', 120)
    jitter = features.get('MDVP:Jitter(%)', 0.01)
    shimmer = features.get('MDVP:Shimmer', 0.05)
    nhr = features.get('NHR', 0.02)
    hnr = features.get('HNR', 20)
    
    # Simple scoring system based on typical Parkinson's indicators
    risk_score = 0
    
    # Fundamental frequency (lower is more concerning)
    if mdvp_fo < 100:
        risk_score += 0.3
    elif mdvp_fo < 120:
        risk_score += 0.1
    
    # Jitter (higher is more concerning)
    if jitter > 0.02:
        risk_score += 0.3
    elif jitter > 0.01:
        risk_score += 0.15
    
    # Shimmer (higher is more concerning)
    if shimmer > 0.08:
        risk_score += 0.2
    elif shimmer > 0.05:
        risk_score += 0.1
    
    # Noise ratio (higher is more concerning)
    if nhr > 0.05:
        risk_score += 0.2
    elif nhr > 0.03:
        risk_score += 0.1
    
    # Harmonics ratio (lower is more concerning)
    if hnr < 15:
        risk_score += 0.2
    elif hnr < 18:
        risk_score += 0.1
    
    # Convert to probability
    risk_probability = min(risk_score, 0.95)  # Cap at 95%
    healthy_probability = 1 - risk_probability
    
    return {
        'risk_probability': risk_probability,
        'healthy_probability': healthy_probability,
        'risk_score': risk_score
    }

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Parkinson\'s Disease Detection Demo</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #7f8c8d;">Voice Feature Analysis System</p>', unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Loading dataset..."):
        df, stats = load_data()
    
    if df is None:
        st.error("❌ Failed to load the dataset. Please check if 'parkinsons1.csv' exists.")
        return
    
    # Display dataset info
    st.markdown("## 📊 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", stats['total_samples'])
    with col2:
        st.metric("Parkinson's Cases", stats['parkinson_cases'])
    with col3:
        st.metric("Healthy Cases", stats['healthy_cases'])
    with col4:
        st.metric("Features", stats['features'])
    
    # Analysis section
    st.markdown("## 🎤 Voice Feature Analysis")
    
    analysis_type = st.selectbox(
        "Choose Analysis Type",
        ["Manual Feature Input", "Dataset Exploration", "Risk Assessment"]
    )
    
    if analysis_type == "Manual Feature Input":
        st.markdown("### Enter Voice Features")
        st.markdown("Adjust the voice parameters below to get a risk assessment:")
        
        # Create input fields for key features
        col1, col2 = st.columns(2)
        
        with col1:
            mdvp_fo = st.number_input("MDVP:Fo(Hz) - Average vocal frequency", 
                                    value=120.0, min_value=50.0, max_value=300.0,
                                    help="Typical range: 100-200 Hz")
            mdvp_jitter = st.number_input("MDVP:Jitter(%) - Frequency variation", 
                                        value=0.01, min_value=0.0, max_value=0.1,
                                        help="Higher values indicate voice instability")
            mdvp_shimmer = st.number_input("MDVP:Shimmer - Amplitude variation", 
                                         value=0.05, min_value=0.0, max_value=1.0,
                                         help="Higher values indicate amplitude instability")
        
        with col2:
            nhr = st.number_input("NHR - Noise-to-harmonics ratio", 
                                value=0.02, min_value=0.0, max_value=1.0,
                                help="Higher values indicate more noise in voice")
            hnr = st.number_input("HNR - Harmonics-to-noise ratio", 
                                value=20.0, min_value=0.0, max_value=50.0,
                                help="Higher values indicate clearer voice")
        
        if st.button("🔍 Analyze Voice Features", type="primary"):
            # Create feature dictionary
            features = {
                'MDVP:Fo(Hz)': mdvp_fo,
                'MDVP:Jitter(%)': mdvp_jitter,
                'MDVP:Shimmer': mdvp_shimmer,
                'NHR': nhr,
                'HNR': hnr
            }
            
            # Calculate risk
            result = simple_parkinson_risk_calculator(features)
            
            st.markdown("## 📊 Analysis Results")
            
            # Risk assessment
            risk_level = result['risk_probability']
            
            if risk_level > 0.7:
                risk_color = "🔴"
                risk_text = "High Risk"
                confidence_class = "confidence-high"
            elif risk_level > 0.4:
                risk_color = "🟡"
                risk_text = "Moderate Risk"
                confidence_class = "confidence-medium"
            else:
                risk_color = "🟢"
                risk_text = "Low Risk"
                confidence_class = "confidence-low"
            
            st.markdown(f"""
            <div class="prediction-box">
                <h3>{risk_color} Risk Assessment: {risk_text}</h3>
                <p><strong>Parkinson's Risk:</strong> {risk_level:.1%}</p>
                <p><strong>Healthy Probability:</strong> {result['healthy_probability']:.1%}</p>
                <p><strong>Risk Score:</strong> <span class="{confidence_class}">{result['risk_score']:.2f}</span></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Feature analysis
            st.markdown("### 🔍 Feature Analysis")
            
            # Create a more visible feature analysis
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**🎵 Fundamental Frequency**")
                if mdvp_fo < 100:
                    st.error("⚠️ Low frequency (concerning)")
                elif mdvp_fo < 120:
                    st.warning("⚡ Slightly low")
                else:
                    st.success("✅ Normal")
                st.write(f"Value: {mdvp_fo:.1f} Hz")
            
            with col2:
                st.markdown("**📊 Jitter (Frequency Stability)**")
                if mdvp_jitter > 0.02:
                    st.error("⚠️ High jitter (unstable)")
                elif mdvp_jitter > 0.01:
                    st.warning("⚡ Moderate jitter")
                else:
                    st.success("✅ Low jitter (stable)")
                st.write(f"Value: {mdvp_jitter:.3f}%")
            
            with col3:
                st.markdown("**📈 Shimmer (Amplitude Stability)**")
                if mdvp_shimmer > 0.08:
                    st.error("⚠️ High shimmer (unstable)")
                elif mdvp_shimmer > 0.05:
                    st.warning("⚡ Moderate shimmer")
                else:
                    st.success("✅ Low shimmer (stable)")
                st.write(f"Value: {mdvp_shimmer:.3f}")
    
    elif analysis_type == "Dataset Exploration":
        st.markdown("### 📈 Dataset Statistics")
        
        # Show basic statistics
        st.markdown("#### Feature Distributions")
        
        # Select a feature to explore
        feature_columns = [col for col in df.columns if col not in ['name', 'status']]
        selected_feature = st.selectbox("Select feature to explore", feature_columns)
        
        if selected_feature:
            # Create simple statistics
            healthy_data = df[df['status'] == 0][selected_feature]
            parkinson_data = df[df['status'] == 1][selected_feature]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Healthy Group**")
                st.write(f"Mean: {healthy_data.mean():.4f}")
                st.write(f"Std: {healthy_data.std():.4f}")
                st.write(f"Min: {healthy_data.min():.4f}")
                st.write(f"Max: {healthy_data.max():.4f}")
            
            with col2:
                st.markdown("**Parkinson's Group**")
                st.write(f"Mean: {parkinson_data.mean():.4f}")
                st.write(f"Std: {parkinson_data.std():.4f}")
                st.write(f"Min: {parkinson_data.min():.4f}")
                st.write(f"Max: {parkinson_data.max():.4f}")
            
            # Simple statistics comparison
            st.markdown("#### Distribution Comparison")
            
            comparison_df = pd.DataFrame({
                'Group': ['Healthy', "Parkinson's"],
                'Mean': [healthy_data.mean(), parkinson_data.mean()],
                'Std Dev': [healthy_data.std(), parkinson_data.std()],
                'Min': [healthy_data.min(), parkinson_data.min()],
                'Max': [healthy_data.max(), parkinson_data.max()]
            })
            
            st.dataframe(comparison_df, use_container_width=True)
    
    elif analysis_type == "Risk Assessment":
        st.markdown("### 🎯 Batch Risk Assessment")
        
        # Analyze some samples from the dataset
        n_samples = st.slider("Number of samples to analyze", 1, min(20, len(df)), 10)
        
        sample_df = df.sample(n=n_samples, random_state=42)
        
        results = []
        for idx, row in sample_df.iterrows():
            features = {
                'MDVP:Fo(Hz)': row['MDVP:Fo(Hz)'],
                'MDVP:Jitter(%)': row['MDVP:Jitter(%)'],
                'MDVP:Shimmer': row['MDVP:Shimmer'],
                'NHR': row['NHR'],
                'HNR': row['HNR']
            }
            
            result = simple_parkinson_risk_calculator(features)
            true_label = "Parkinson's" if row['status'] == 1 else "Healthy"
            
            results.append({
                'Sample': idx,
                'True Label': true_label,
                'Risk Score': f"{result['risk_score']:.2f}",
                'Risk %': f"{result['risk_probability']:.1%}",
                'Assessment': "High Risk" if result['risk_probability'] > 0.7 else 
                            "Moderate Risk" if result['risk_probability'] > 0.4 else "Low Risk"
            })
        
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)
        
        # Calculate accuracy
        correct_predictions = 0
        for idx, row in sample_df.iterrows():
            features = {
                'MDVP:Fo(Hz)': row['MDVP:Fo(Hz)'],
                'MDVP:Jitter(%)': row['MDVP:Jitter(%)'],
                'MDVP:Shimmer': row['MDVP:Shimmer'],
                'NHR': row['NHR'],
                'HNR': row['HNR']
            }
            result = simple_parkinson_risk_calculator(features)
            predicted = 1 if result['risk_probability'] > 0.5 else 0
            if predicted == row['status']:
                correct_predictions += 1
        
        accuracy = correct_predictions / n_samples
        st.metric("Simple Model Accuracy", f"{accuracy:.1%}")
    
    # Footer
    st.markdown("---")
    st.markdown("### 📝 Important Notes")
    st.info("""
    **Disclaimer**: This is a demonstration system using simplified heuristics for educational purposes only. 
    It should not be used for medical diagnosis. Always consult healthcare professionals for medical decisions.
    
    **Method**: This demo uses a simple scoring system based on voice feature analysis rather than machine learning models.
    """)

if __name__ == "__main__":
    main()
