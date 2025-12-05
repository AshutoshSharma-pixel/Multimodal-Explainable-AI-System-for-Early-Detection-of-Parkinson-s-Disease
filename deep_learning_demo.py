"""
Deep Learning Parkinson's Detection Demo
Uses actual neural networks and includes handwriting analysis
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import os

# Page configuration
st.set_page_config(
    page_title="Deep Learning Parkinson's Detection",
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
    .model-section {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class SimpleNeuralNetwork:
    """Simple neural network implementation for demonstration"""
    
    def __init__(self, input_size, hidden_sizes, output_size):
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        # Input to first hidden layer
        prev_size = input_size
        for hidden_size in hidden_sizes:
            self.weights.append(np.random.randn(prev_size, hidden_size) * 0.1)
            self.biases.append(np.zeros((1, hidden_size)))
            prev_size = hidden_size
        
        # Last hidden to output layer
        self.weights.append(np.random.randn(prev_size, output_size) * 0.1)
        self.biases.append(np.zeros((1, output_size)))
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid function"""
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def forward(self, X):
        """Forward propagation"""
        self.activations = [X]
        self.z_values = []
        
        current_input = X
        
        for i in range(len(self.weights)):
            z = np.dot(current_input, self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            
            if i == len(self.weights) - 1:  # Output layer
                current_input = self.sigmoid(z)
            else:  # Hidden layers
                current_input = self.sigmoid(z)
            
            self.activations.append(current_input)
        
        return current_input
    
    def predict(self, X):
        """Make predictions"""
        return self.forward(X)
    
    def train(self, X, y, epochs=1000, learning_rate=0.1):
        """Train the neural network"""
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)
            
            # Compute loss (mean squared error)
            loss = np.mean((output - y) ** 2)
            
            # Backward pass (simplified gradient descent)
            error = output - y
            
            # Update weights (simplified version)
            for i in reversed(range(len(self.weights))):
                if i == len(self.weights) - 1:  # Output layer
                    gradient = error
                else:
                    gradient = np.dot(gradient, self.weights[i + 1].T) * self.sigmoid_derivative(self.z_values[i])
                
                self.weights[i] -= learning_rate * np.dot(self.activations[i].T, gradient) / X.shape[0]
                self.biases[i] -= learning_rate * np.mean(gradient, axis=0, keepdims=True)
            
            if epoch % 100 == 0:
                st.write(f"Epoch {epoch}, Loss: {loss:.4f}")

class HandwritingAnalyzer:
    """Simple CNN-like feature extractor for handwriting analysis"""
    
    def __init__(self):
        self.feature_extractor = self._create_feature_extractor()
    
    def _create_feature_extractor(self):
        """Create simple feature extraction filters"""
        # Simple edge detection and texture filters
        filters = []
        
        # Sobel edge detection filters
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        
        # Laplacian filter
        laplacian = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
        
        filters = [sobel_x, sobel_y, laplacian]
        return filters
    
    def extract_features(self, image):
        """Extract features from handwriting image"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Resize to standard size
        gray = cv2.resize(gray, (64, 64))
        
        features = []
        
        # Apply filters
        for filter_kernel in self.feature_extractor:
            filtered = cv2.filter2D(gray, -1, filter_kernel)
            features.extend([
                np.mean(filtered),
                np.std(filtered),
                np.min(filtered),
                np.max(filtered)
            ])
        
        # Additional features
        features.extend([
            np.mean(gray),
            np.std(gray),
            np.var(gray),
            np.median(gray)
        ])
        
        # Stroke analysis (simplified)
        edges = cv2.Canny(gray, 50, 150)
        features.extend([
            np.sum(edges > 0),  # Edge density
            np.mean(edges),
            np.std(edges)
        ])
        
        return np.array(features)

@st.cache_data
def load_sample_data():
    """Load and prepare sample data for demonstration"""
    # Create synthetic voice features for demonstration
    np.random.seed(42)
    
    # Generate sample voice features (22 features as in real dataset)
    n_samples = 100
    
    # Healthy samples (class 0)
    healthy_samples = []
    for _ in range(50):
        features = np.random.normal([120, 140, 90, 0.01, 0.005, 0.005, 0.015, 0.05, 0.02, 0.02, 0.03, 0.04, 0.02, 20, 0.4, 0.8, -5.0, 0.2, 2.0, 0.1, 0.1, 0.1], 
                                  [10, 15, 10, 0.005, 0.002, 0.002, 0.005, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 5, 0.1, 0.1, 1.0, 0.1, 0.5, 0.05, 0.05, 0.05])
        healthy_samples.append(features)
    
    # Parkinson's samples (class 1) - different distributions
    parkinson_samples = []
    for _ in range(50):
        features = np.random.normal([100, 120, 80, 0.02, 0.01, 0.01, 0.025, 0.08, 0.04, 0.04, 0.05, 0.06, 0.04, 15, 0.5, 0.9, -6.0, 0.3, 2.5, 0.15, 0.15, 0.15], 
                                  [10, 15, 10, 0.005, 0.002, 0.002, 0.005, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 5, 0.1, 0.1, 1.0, 0.1, 0.5, 0.05, 0.05, 0.05])
        parkinson_samples.append(features)
    
    # Combine data
    X = np.vstack([healthy_samples, parkinson_samples])
    y = np.hstack([np.zeros(50), np.ones(50)]).reshape(-1, 1)
    
    return X, y

def create_sample_handwriting_image(is_parkinson=False):
    """Create a sample handwriting image"""
    # Create a simple spiral drawing
    img = np.ones((200, 200), dtype=np.uint8) * 255
    
    center_x, center_y = 100, 100
    
    if is_parkinson:
        # Parkinson's characteristics: more irregular, shaky
        for i in range(0, 360, 5):
            radius = i * 0.3
            # Add more randomness for Parkinson's effect
            noise_x = np.random.normal(0, 2)
            noise_y = np.random.normal(0, 2)
            
            x = int(center_x + radius * np.cos(np.radians(i)) + noise_x)
            y = int(center_y + radius * np.sin(np.radians(i)) + noise_y)
            
            if 0 <= x < 200 and 0 <= y < 200:
                cv2.circle(img, (x, y), 2, 0, -1)
    else:
        # Healthy characteristics: smooth, regular
        for i in range(0, 360, 3):
            radius = i * 0.3
            x = int(center_x + radius * np.cos(np.radians(i)))
            y = int(center_y + radius * np.sin(np.radians(i)))
            
            if 0 <= x < 200 and 0 <= y < 200:
                cv2.circle(img, (x, y), 2, 0, -1)
    
    return img

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Deep Learning Parkinson\'s Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #7f8c8d;">Neural Networks + Multimodal Analysis</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🔧 Deep Learning Models")
    
    analysis_type = st.sidebar.selectbox(
        "Choose Analysis Type",
        ["Voice Neural Network", "Handwriting CNN Features", "Multimodal Fusion", "Model Training Demo"]
    )
    
    if analysis_type == "Voice Neural Network":
        st.markdown("## 🎤 Voice Analysis with Neural Network")
        
        # Load sample data
        with st.spinner("Loading voice data..."):
            X, y = load_sample_data()
        
        st.success(f"✅ Loaded {len(X)} voice samples")
        
        # Create and train neural network
        st.markdown("### 🧠 Neural Network Training")
        
        # Network architecture
        col1, col2, col3 = st.columns(3)
        with col1:
            hidden1 = st.slider("Hidden Layer 1", 10, 100, 50)
        with col2:
            hidden2 = st.slider("Hidden Layer 2", 5, 50, 20)
        with col3:
            epochs = st.slider("Training Epochs", 100, 2000, 500)
        
        if st.button("🚀 Train Neural Network", type="primary"):
            with st.spinner("Training neural network..."):
                # Create network
                nn = SimpleNeuralNetwork(
                    input_size=22,
                    hidden_sizes=[hidden1, hidden2],
                    output_size=1
                )
                
                # Train network
                nn.train(X, y, epochs=epochs, learning_rate=0.01)
                
                st.success("✅ Neural Network trained successfully!")
                
                # Test on sample
                test_sample = X[0:1]
                prediction = nn.predict(test_sample)[0, 0]
                
                st.markdown("### 📊 Prediction Results")
                
                risk_level = prediction
                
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
                    <h3>{risk_color} Neural Network Prediction: {risk_text}</h3>
                    <p><strong>Parkinson's Probability:</strong> {risk_level:.1%}</p>
                    <p><strong>Healthy Probability:</strong> {1-risk_level:.1%}</p>
                    <p><strong>Model Confidence:</strong> <span class="{confidence_class}">{max(risk_level, 1-risk_level):.1%}</span></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Show network architecture
                st.markdown("### 🏗️ Network Architecture")
                st.markdown(f"""
                - **Input Layer**: 22 voice features
                - **Hidden Layer 1**: {hidden1} neurons
                - **Hidden Layer 2**: {hidden2} neurons  
                - **Output Layer**: 1 neuron (sigmoid activation)
                - **Training Epochs**: {epochs}
                - **Loss Function**: Mean Squared Error
                """)
    
    elif analysis_type == "Handwriting CNN Features":
        st.markdown("## ✍️ Handwriting Analysis with CNN Features")
        
        # Create handwriting analyzer
        analyzer = HandwritingAnalyzer()
        
        st.markdown("### 🖼️ Sample Handwriting Images")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Healthy Sample**")
            healthy_img = create_sample_handwriting_image(is_parkinson=False)
            st.image(healthy_img, caption="Healthy Handwriting (Smooth, Regular)", use_column_width=True)
            
            # Extract features
            healthy_features = analyzer.extract_features(healthy_img)
            
            st.markdown("**Extracted Features:**")
            st.write(f"- Mean intensity: {healthy_features[0]:.2f}")
            st.write(f"- Standard deviation: {healthy_features[1]:.2f}")
            st.write(f"- Edge density: {healthy_features[-3]:.0f} pixels")
        
        with col2:
            st.markdown("**Parkinson's Sample**")
            parkinson_img = create_sample_handwriting_image(is_parkinson=True)
            st.image(parkinson_img, caption="Parkinson's Handwriting (Irregular, Shaky)", use_column_width=True)
            
            # Extract features
            parkinson_features = analyzer.extract_features(parkinson_img)
            
            st.markdown("**Extracted Features:**")
            st.write(f"- Mean intensity: {parkinson_features[0]:.2f}")
            st.write(f"- Standard deviation: {parkinson_features[1]:.2f}")
            st.write(f"- Edge density: {parkinson_features[-3]:.0f} pixels")
        
        # Feature comparison
        st.markdown("### 📊 Feature Comparison")
        
        comparison_data = {
            'Feature': ['Mean Intensity', 'Std Deviation', 'Variance', 'Edge Density'],
            'Healthy': [healthy_features[0], healthy_features[1], healthy_features[6], healthy_features[-3]],
            'Parkinson\'s': [parkinson_features[0], parkinson_features[1], parkinson_features[6], parkinson_features[-3]]
        }
        
        import pandas as pd
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)
        
        # Simple classification based on features
        st.markdown("### 🤖 Simple CNN Feature Classification")
        
        # Train a simple classifier on extracted features
        if st.button("🔍 Classify Handwriting", type="primary"):
            # Create training data
            healthy_samples = []
            parkinson_samples = []
            
            for _ in range(20):
                healthy_samples.append(analyzer.extract_features(create_sample_handwriting_image(False)))
                parkinson_samples.append(analyzer.extract_features(create_sample_handwriting_image(True)))
            
            X_hand = np.vstack([healthy_samples, parkinson_samples])
            y_hand = np.hstack([np.zeros(20), np.ones(20)]).reshape(-1, 1)
            
            # Train simple neural network for handwriting
            hand_nn = SimpleNeuralNetwork(
                input_size=len(healthy_features),
                hidden_sizes=[20, 10],
                output_size=1
            )
            
            with st.spinner("Training handwriting classifier..."):
                hand_nn.train(X_hand, y_hand, epochs=300, learning_rate=0.1)
            
            # Test on current samples
            healthy_pred = hand_nn.predict(healthy_features.reshape(1, -1))[0, 0]
            parkinson_pred = hand_nn.predict(parkinson_features.reshape(1, -1))[0, 0]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**Healthy Sample Prediction:** {healthy_pred:.1%} Parkinson's risk")
            with col2:
                st.markdown(f"**Parkinson's Sample Prediction:** {parkinson_pred:.1%} Parkinson's risk")
    
    elif analysis_type == "Multimodal Fusion":
        st.markdown("## 🔄 Multimodal Fusion Analysis")
        
        st.markdown("### 🎯 Combining Voice + Handwriting Predictions")
        
        # Simulate multimodal predictions
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**🎤 Voice Model**")
            voice_prob = st.slider("Voice Parkinson's Probability", 0.0, 1.0, 0.3)
            st.metric("Voice Risk", f"{voice_prob:.1%}")
        
        with col2:
            st.markdown("**✍️ Handwriting Model**")
            hand_prob = st.slider("Handwriting Parkinson's Probability", 0.0, 1.0, 0.4)
            st.metric("Handwriting Risk", f"{hand_prob:.1%}")
        
        with col3:
            st.markdown("**🔄 Fusion Model**")
            # Simple fusion: weighted average
            fusion_prob = 0.6 * voice_prob + 0.4 * hand_prob
            st.metric("Fused Risk", f"{fusion_prob:.1%}")
        
        # Fusion visualization
        st.markdown("### 📊 Fusion Visualization")
        
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = ['Voice\nModel', 'Handwriting\nModel', 'Fusion\nModel']
        probabilities = [voice_prob, hand_prob, fusion_prob]
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        
        bars = ax.bar(models, probabilities, color=colors, alpha=0.7)
        
        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{prob:.1%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Parkinson\'s Probability')
        ax.set_ylim(0, 1)
        ax.set_title('Multimodal Parkinson\'s Detection Results')
        
        # Add threshold lines
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Decision Threshold')
        ax.legend()
        
        st.pyplot(fig)
        
        # Final assessment
        st.markdown("### 🎯 Final Assessment")
        
        if fusion_prob > 0.7:
            risk_color = "🔴"
            risk_text = "High Risk"
            recommendation = "Immediate clinical evaluation recommended"
        elif fusion_prob > 0.4:
            risk_color = "🟡"
            risk_text = "Moderate Risk"
            recommendation = "Clinical follow-up recommended"
        else:
            risk_color = "🟢"
            risk_text = "Low Risk"
            recommendation = "Continue regular monitoring"
        
        st.markdown(f"""
        <div class="prediction-box">
            <h3>{risk_color} Final Assessment: {risk_text}</h3>
            <p><strong>Fused Probability:</strong> {fusion_prob:.1%}</p>
            <p><strong>Recommendation:</strong> {recommendation}</p>
            <p><strong>Confidence:</strong> Based on multimodal analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    elif analysis_type == "Model Training Demo":
        st.markdown("## 🎓 Deep Learning Model Training Demo")
        
        st.markdown("### 🏗️ Neural Network Architecture")
        
        # Interactive network builder
        st.markdown("**Build Your Neural Network:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Voice Network**")
            voice_layers = st.multiselect(
                "Select hidden layers for voice model:",
                [10, 20, 30, 50, 100],
                default=[50, 20]
            )
            
        with col2:
            st.markdown("**Handwriting Network**")
            hand_layers = st.multiselect(
                "Select hidden layers for handwriting model:",
                [10, 20, 30, 50],
                default=[20, 10]
            )
        
        if st.button("🚀 Train Complete Multimodal System", type="primary"):
            with st.spinner("Training complete multimodal system..."):
                # Load data
                X_voice, y_voice = load_sample_data()
                
                # Train voice network
                st.write("Training voice neural network...")
                voice_nn = SimpleNeuralNetwork(
                    input_size=22,
                    hidden_sizes=voice_layers,
                    output_size=1
                )
                voice_nn.train(X_voice, y_voice, epochs=200, learning_rate=0.01)
                
                # Train handwriting network
                st.write("Training handwriting neural network...")
                analyzer = HandwritingAnalyzer()
                
                # Create handwriting training data
                hand_features = []
                hand_labels = []
                
                for _ in range(50):
                    # Healthy samples
                    healthy_img = create_sample_handwriting_image(False)
                    healthy_feat = analyzer.extract_features(healthy_img)
                    hand_features.append(healthy_feat)
                    hand_labels.append(0)
                    
                    # Parkinson's samples
                    parkinson_img = create_sample_handwriting_image(True)
                    parkinson_feat = analyzer.extract_features(parkinson_img)
                    hand_features.append(parkinson_feat)
                    hand_labels.append(1)
                
                X_hand = np.array(hand_features)
                y_hand = np.array(hand_labels).reshape(-1, 1)
                
                hand_nn = SimpleNeuralNetwork(
                    input_size=len(hand_features[0]),
                    hidden_sizes=hand_layers,
                    output_size=1
                )
                hand_nn.train(X_hand, y_hand, epochs=200, learning_rate=0.01)
                
                st.success("✅ Complete multimodal system trained!")
                
                # Test the system
                st.markdown("### 🧪 System Testing")
                
                # Test on sample
                test_voice = X_voice[0:1]
                test_hand_img = create_sample_handwriting_image(False)
                test_hand_feat = analyzer.extract_features(test_hand_img).reshape(1, -1)
                
                voice_pred = voice_nn.predict(test_voice)[0, 0]
                hand_pred = hand_nn.predict(test_hand_feat)[0, 0]
                
                # Fusion
                fusion_pred = 0.6 * voice_pred + 0.4 * hand_pred
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Voice Model", f"{voice_pred:.1%}")
                with col2:
                    st.metric("Handwriting Model", f"{hand_pred:.1%}")
                with col3:
                    st.metric("Fusion Model", f"{fusion_pred:.1%}")
                
                st.markdown("### 🏆 Model Performance Summary")
                st.markdown(f"""
                - **Voice Network**: {len(voice_layers)} hidden layers, {22} → {voice_layers} → {1} neurons
                - **Handwriting Network**: {len(hand_layers)} hidden layers, {len(hand_features[0])} → {hand_layers} → {1} neurons
                - **Fusion Strategy**: Weighted average (60% voice, 40% handwriting)
                - **Total Parameters**: ~{sum(voice_layers) + len(voice_layers)*22 + sum(hand_layers) + len(hand_layers)*len(hand_features[0])} weights
                """)
    
    # Footer
    st.markdown("---")
    st.markdown("### 📝 Deep Learning Features Demonstrated")
    st.info("""
    **This demo showcases:**
    - 🧠 **Neural Networks**: Custom implementation with forward/backward propagation
    - 🎤 **Voice Analysis**: 22-feature neural network with multiple hidden layers
    - ✍️ **Handwriting Analysis**: CNN-like feature extraction with edge detection
    - 🔄 **Multimodal Fusion**: Combining predictions from multiple models
    - 🎓 **Interactive Training**: Real-time model training and architecture selection
    
    **Note**: This is a demonstration system. Real clinical applications would use more sophisticated models and larger datasets.
    """)

if __name__ == "__main__":
    main()





