"""
Simplified Demo for Multimodal Parkinson's Detection
Works with existing environment without complex dependencies
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Multimodal Parkinson's Detection",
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
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-high { color: #27ae60; font-weight: bold; }
    .confidence-medium { color: #f39c12; font-weight: bold; }
    .confidence-low { color: #e74c3c; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_train_voice_model():
    """Load data and train a simple voice model"""
    try:
        # Load data
        df = pd.read_csv('parkinsons1.csv')
        
        # Prepare features
        X = df.drop(columns=['name', 'status'], axis=1)
        y = df['status']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = SVC(kernel='linear', probability=True)
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
        test_acc = accuracy_score(y_test, model.predict(X_test_scaled))
        
        return {
            'model': model,
            'scaler': scaler,
            'feature_names': X.columns.tolist(),
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'training_data': X_train,
            'test_data': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
    except Exception as e:
        st.error(f"Error loading voice data: {str(e)}")
        return None

def predict_voice_features(features, model_info):
    """Predict using voice features"""
    if model_info is None:
        return None
    
    model = model_info['model']
    scaler = model_info['scaler']
    
    # Scale features
    features_scaled = scaler.transform(features.reshape(1, -1))
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    return {
        'prediction': prediction,
        'probabilities': probabilities,
        'confidence': max(probabilities)
    }

def create_feature_importance_plot(model_info):
    """Create feature importance plot"""
    if model_info is None:
        return None
    
    model = model_info['model']
    feature_names = model_info['feature_names']
    
    # Get feature importance from SVM coefficients
    importance = np.abs(model.coef_[0])
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=True).tail(15)
    
    # Create plot
    fig = px.bar(importance_df, x='importance', y='feature', orientation='h',
                 title='Top 15 Most Important Voice Features',
                 labels={'importance': 'Feature Importance', 'feature': 'Voice Features'})
    
    fig.update_layout(height=500)
    return fig

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Multimodal Parkinson\'s Disease Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #7f8c8d;">AI-Powered Voice Analysis with Explainable Predictions</p>', unsafe_allow_html=True)
    
    # Load model
    with st.spinner("Loading and training voice model..."):
        model_info = load_and_train_voice_model()
    
    if model_info is None:
        st.error("❌ Failed to load the system. Please check if 'parkinsons1.csv' exists.")
        return
    
    # Display model performance
    st.markdown("## 📊 Model Performance")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Training Accuracy", f"{model_info['train_accuracy']:.1%}")
    with col2:
        st.metric("Test Accuracy", f"{model_info['test_accuracy']:.1%}")
    with col3:
        st.metric("Features", len(model_info['feature_names']))
    
    # Sidebar for analysis
    st.sidebar.title("🔧 Analysis Options")
    
    analysis_type = st.sidebar.selectbox(
        "Analysis Type",
        ["Manual Feature Input", "Sample Data Analysis", "Feature Importance"]
    )
    
    if analysis_type == "Manual Feature Input":
        st.markdown("## 🎤 Voice Feature Analysis")
        st.markdown("Enter voice features manually to get a prediction:")
        
        # Create input fields for key features
        col1, col2 = st.columns(2)
        
        with col1:
            mdvp_fo = st.number_input("MDVP:Fo(Hz) - Average vocal frequency", 
                                    value=120.0, min_value=50.0, max_value=300.0)
            mdvp_jitter = st.number_input("MDVP:Jitter(%) - Frequency variation", 
                                        value=0.01, min_value=0.0, max_value=0.1)
            mdvp_shimmer = st.number_input("MDVP:Shimmer - Amplitude variation", 
                                         value=0.05, min_value=0.0, max_value=1.0)
            nhr = st.number_input("NHR - Noise-to-harmonics ratio", 
                                value=0.02, min_value=0.0, max_value=1.0)
            hnr = st.number_input("HNR - Harmonics-to-noise ratio", 
                                value=20.0, min_value=0.0, max_value=50.0)
        
        with col2:
            rpde = st.number_input("RPDE - Recurrence period density entropy", 
                                 value=0.4, min_value=0.0, max_value=1.0)
            dfa = st.number_input("DFA - Detrended fluctuation analysis", 
                                value=0.8, min_value=0.0, max_value=1.0)
            spread1 = st.number_input("Spread1 - Nonlinear measure", 
                                    value=-5.0, min_value=-10.0, max_value=0.0)
            spread2 = st.number_input("Spread2 - Nonlinear measure", 
                                    value=0.2, min_value=0.0, max_value=1.0)
            d2 = st.number_input("D2 - Correlation dimension", 
                               value=2.0, min_value=0.0, max_value=5.0)
        
        # Create feature vector
        if st.button("🔍 Analyze Voice Features", type="primary"):
            # Create feature vector (using sample values for missing features)
            feature_vector = np.array([
                mdvp_fo, 120.0, 100.0,  # MDVP:Fo, Fhi, Flo
                mdvp_jitter, 0.0001, 0.005, 0.005, 0.015,  # Jitter features
                mdvp_shimmer, 0.5, 0.02, 0.02, 0.03, 0.04,  # Shimmer features
                nhr, hnr,  # Noise features
                rpde, dfa, spread1, spread2, d2, 0.1  # Nonlinear features
            ])
            
            # Make prediction
            prediction = predict_voice_features(feature_vector, model_info)
            
            if prediction:
                st.markdown("## 📊 Analysis Results")
                
                # Risk assessment
                risk_level = prediction['probabilities'][1]
                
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
                    <p><strong>Parkinson's Probability:</strong> {risk_level:.1%}</p>
                    <p><strong>Healthy Probability:</strong> {prediction['probabilities'][0]:.1%}</p>
                    <p><strong>Confidence Level:</strong> <span class="{confidence_class}">{prediction['confidence']:.1%}</span></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Visualization
                fig = go.Figure(data=[
                    go.Bar(x=['Healthy', 'Parkinson\'s'], 
                          y=prediction['probabilities'],
                          marker_color=['green', 'red'])
                ])
                fig.update_layout(
                    title='Prediction Probabilities',
                    xaxis_title='Class',
                    yaxis_title='Probability',
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "Sample Data Analysis":
        st.markdown("## 📊 Sample Data Analysis")
        
        # Analyze some test samples
        test_data = model_info['test_data']
        test_labels = model_info['y_test']
        
        # Get predictions for test samples
        test_scaled = model_info['scaler'].transform(test_data)
        test_predictions = model_info['model'].predict(test_scaled)
        test_probabilities = model_info['model'].predict_proba(test_scaled)
        
        # Show sample results
        n_samples = st.slider("Number of samples to analyze", 1, min(10, len(test_data)), 5)
        
        results_data = []
        for i in range(n_samples):
            true_label = test_labels.iloc[i]
            pred_label = test_predictions[i]
            pred_prob = test_probabilities[i]
            
            results_data.append({
                'Sample': i+1,
                'True Label': 'Parkinson\'s' if true_label == 1 else 'Healthy',
                'Predicted': 'Parkinson\'s' if pred_label == 1 else 'Healthy',
                'Correct': '✅' if true_label == pred_label else '❌',
                'Parkinson\'s Prob': f"{pred_prob[1]:.1%}",
                'Confidence': f"{max(pred_prob):.1%}"
            })
        
        results_df = pd.DataFrame(results_data)
        st.dataframe(results_df, use_container_width=True)
        
        # Overall accuracy
        accuracy = accuracy_score(test_labels[:n_samples], test_predictions[:n_samples])
        st.metric("Accuracy on Selected Samples", f"{accuracy:.1%}")
    
    elif analysis_type == "Feature Importance":
        st.markdown("## 🔍 Feature Importance Analysis")
        
        # Create feature importance plot
        importance_fig = create_feature_importance_plot(model_info)
        if importance_fig:
            st.plotly_chart(importance_fig, use_container_width=True)
        
        # Show feature descriptions
        st.markdown("### 📋 Feature Descriptions")
        
        feature_descriptions = {
            'MDVP:Fo(Hz)': 'Average vocal fundamental frequency - indicates voice pitch',
            'MDVP:Fhi(Hz)': 'Maximum fundamental frequency - voice pitch variation',
            'MDVP:Flo(Hz)': 'Minimum fundamental frequency - voice pitch range',
            'MDVP:Jitter(%)': 'Frequency variation - voice stability measure',
            'MDVP:Shimmer': 'Amplitude variation - voice amplitude stability',
            'NHR': 'Noise-to-harmonics ratio - voice quality measure',
            'HNR': 'Harmonics-to-noise ratio - voice clarity measure',
            'RPDE': 'Recurrence period density entropy - nonlinear complexity',
            'DFA': 'Detrended fluctuation analysis - signal regularity',
            'spread1': 'Nonlinear measure - signal complexity',
            'spread2': 'Nonlinear measure - signal variation',
            'D2': 'Correlation dimension - system complexity'
        }
        
        for feature, description in feature_descriptions.items():
            st.markdown(f"**{feature}**: {description}")
    
    # Footer
    st.markdown("---")
    st.markdown("### 📝 Clinical Disclaimer")
    st.info("""
    **Important**: This is a demonstration system for educational and research purposes only. 
    It should not be used as the sole basis for clinical decisions. Always consult with 
    qualified healthcare professionals for medical diagnosis and treatment decisions.
    """)

if __name__ == "__main__":
    main()





