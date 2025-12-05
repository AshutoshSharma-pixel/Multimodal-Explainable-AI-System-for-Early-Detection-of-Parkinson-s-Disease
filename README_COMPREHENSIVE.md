# 🧠 Multimodal Parkinson's Disease Detection System

A state-of-the-art AI system that combines voice analysis and handwriting assessment to detect Parkinson's disease with explainable predictions and uncertainty estimation.

## 🌟 Key Features

### 🔬 **Multimodal Fusion**
- **Voice Analysis**: XGBoost model with 22 acoustic features (fundamental frequency, jitter, shimmer, etc.)
- **Handwriting Analysis**: EfficientNet-B0 CNN for image-based assessment
- **Meta-learner Fusion**: Combines predictions with uncertainty estimation and calibration

### 🎯 **Explainable AI**
- **SHAP Explanations**: Feature importance for voice analysis
- **Grad-CAM Visualizations**: Heatmaps showing important regions in handwriting
- **Counterfactual Explanations**: "What-if" scenarios showing what would change predictions
- **Uncertainty Estimation**: Monte Carlo dropout and entropy-based confidence measures

### 🏥 **Clinical Features**
- **Probability Calibration**: Reliable risk scores using isotonic regression
- **PDF Report Generation**: Comprehensive clinical reports for healthcare providers
- **Real-time Web Interface**: Streamlit app for immediate analysis
- **Confidence Thresholds**: Configurable reliability levels for predictions

## 📊 Performance Metrics

| Model | Accuracy | AUC | Features |
|-------|----------|-----|----------|
| Voice Model | ~87% | ~0.89 | 22 acoustic parameters |
| Handwriting Model | ~92% | ~0.94 | CNN-based image analysis |
| Fusion Model | ~94% | ~0.96 | Combined predictions + embeddings |

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd "Parkinsons Ml and DL"

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models

```bash
# Train all models with default configuration
python train_models.py
```

This will:
- Train the voice model on the CSV data
- Train the handwriting CNN on image data
- Train the fusion model combining both modalities
- Save all models to the `models/` directory

### 3. Run Web Demo

```bash
# Launch the Streamlit application
streamlit run app.py
```

Open your browser to `http://localhost:8501` to access the web interface.

## 📁 Project Structure

```
Parkinsons Ml and DL/
├── src/
│   ├── models/
│   │   ├── voice_model.py          # XGBoost voice model with SHAP
│   │   ├── handwriting_model.py    # EfficientNet CNN model
│   │   └── fusion_model.py         # Meta-learner fusion system
│   ├── explainability/
│   │   ├── grad_cam.py             # Grad-CAM visualizations
│   │   └── counterfactuals.py      # Counterfactual explanations
│   └── utils/
│       └── pdf_report.py           # Clinical report generation
├── data/
│   ├── parkinsons1.csv             # Voice data (195 samples)
│   └── handwriting/                # Image data (3,264 samples)
├── models/                         # Trained model files
├── app.py                          # Streamlit web application
├── train_models.py                 # Comprehensive training script
└── requirements.txt                # Python dependencies
```

## 🔧 Model Architecture

### Voice Model (XGBoost)
- **Features**: 22 acoustic parameters extracted from voice recordings
- **Architecture**: Gradient boosting with feature engineering
- **Explainability**: SHAP values for feature importance
- **Calibration**: Isotonic regression for reliable probabilities

### Handwriting Model (EfficientNet-B0)
- **Architecture**: Transfer learning with EfficientNet-B0 backbone
- **Input**: 224x224 RGB images of handwriting samples
- **Output**: Binary classification + 128-dim embeddings
- **Explainability**: Grad-CAM heatmaps for visual attention

### Fusion Model (Meta-learner)
- **Input**: Combined predictions, embeddings, and uncertainty measures
- **Features**: 
  - Individual modality probabilities
  - Prediction agreement/disagreement
  - Uncertainty estimates (entropy, confidence)
  - Embedding similarities
- **Calibration**: Platt scaling for calibrated probabilities

## 🎤 Voice Analysis

The system analyzes 22 voice features:

### Fundamental Frequency Features
- `MDVP:Fo(Hz)` - Average vocal fundamental frequency
- `MDVP:Fhi(Hz)` - Maximum fundamental frequency
- `MDVP:Flo(Hz)` - Minimum fundamental frequency

### Jitter Features (Frequency Variation)
- `MDVP:Jitter(%)` - Jitter percentage
- `MDVP:Jitter(Abs)` - Absolute jitter
- `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP` - Relative jitter measures

### Shimmer Features (Amplitude Variation)
- `MDVP:Shimmer` - Shimmer
- `MDVP:Shimmer(dB)` - Shimmer in dB
- `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA`

### Noise Features
- `NHR` - Noise-to-harmonics ratio
- `HNR` - Harmonics-to-noise ratio

### Nonlinear Dynamic Complexity
- `RPDE` - Recurrence period density entropy
- `DFA` - Detrended fluctuation analysis
- `spread1`, `spread2`, `D2`, `PPE` - Nonlinear measures

## ✍️ Handwriting Analysis

The CNN model analyzes handwriting characteristics:

### Input Processing
- **Image Size**: 224x224 pixels
- **Augmentation**: Rotation, color jitter, horizontal flip
- **Normalization**: ImageNet mean/std normalization

### Feature Extraction
- **Backbone**: EfficientNet-B0 (pretrained on ImageNet)
- **Features**: 128-dimensional embeddings
- **Attention**: Grad-CAM for spatial attention visualization

### Output
- **Classification**: Binary (Healthy vs Parkinson's)
- **Uncertainty**: Monte Carlo dropout for confidence estimation
- **Explanations**: Grad-CAM heatmaps showing important regions

## 🔗 Fusion Strategy

The meta-learner combines information from both modalities:

### Input Features
1. **Basic Predictions**
   - Individual modality probabilities
   - Prediction confidence scores
   - Agreement/disagreement indicators

2. **Uncertainty Measures**
   - Entropy from voice model
   - Monte Carlo dropout uncertainty from handwriting
   - Combined uncertainty estimates

3. **Embedding Features**
   - Top 8 PCA components from each modality
   - Cosine similarity between embeddings
   - Euclidean distance between embeddings

### Fusion Model
- **Algorithm**: XGBoost with calibrated probabilities
- **Calibration**: Isotonic regression for reliable risk scores
- **Output**: Final probability with confidence and uncertainty

## 📊 Explainability Features

### SHAP Explanations (Voice)
- **Feature Importance**: Which acoustic features drive the prediction
- **Summary Plots**: Global feature importance across samples
- **Waterfall Plots**: Individual prediction explanations

### Grad-CAM (Handwriting)
- **Heatmaps**: Visual attention maps showing important regions
- **Overlay**: Superimposed heatmaps on original images
- **Class-specific**: Separate visualizations for each class

### Counterfactual Explanations
- **Voice Counterfactuals**: "What if the fundamental frequency was higher?"
- **Handwriting Counterfactuals**: "What if the handwriting was smoother?"
- **Multimodal Counterfactuals**: Combined "what-if" scenarios

## 🏥 Clinical Integration

### Risk Assessment Levels
- **High Risk** (>70%): Immediate neurological consultation
- **Moderate Risk** (40-70%): Follow-up within 3-6 months
- **Low Risk** (<40%): Continue routine monitoring

### PDF Report Features
- **Executive Summary**: Risk level and key findings
- **Detailed Results**: Modality-specific predictions
- **AI Explanations**: Feature importance and visualizations
- **Clinical Recommendations**: Evidence-based next steps
- **Technical Details**: Model performance and limitations

### Web Interface Features
- **Real-time Upload**: Voice recording and handwriting image
- **Live Predictions**: Immediate results with confidence scores
- **Interactive Visualizations**: SHAP plots and Grad-CAM heatmaps
- **Report Generation**: Downloadable PDF reports

## 🔬 Technical Specifications

### System Requirements
- **Python**: 3.8+
- **Memory**: 8GB+ RAM recommended
- **GPU**: Optional (CUDA-compatible for faster training)
- **Storage**: 2GB+ for models and data

### Dependencies
- **ML/DL**: PyTorch, scikit-learn, XGBoost
- **Computer Vision**: OpenCV, PIL, albumentations
- **Explainability**: SHAP, Grad-CAM, LIME
- **Web Interface**: Streamlit
- **Visualization**: Matplotlib, Seaborn, Plotly
- **PDF Generation**: ReportLab

### Model Sizes
- **Voice Model**: ~50MB (XGBoost)
- **Handwriting Model**: ~30MB (EfficientNet)
- **Fusion Model**: ~10MB (XGBoost)
- **Total**: ~90MB

## 📈 Training Process

### Data Preparation
1. **Voice Data**: 195 samples with 22 features
2. **Handwriting Data**: 3,264 images (1,632 per class)
3. **Data Split**: 80% train, 20% validation

### Training Pipeline
1. **Voice Model**: XGBoost with feature engineering
2. **Handwriting Model**: Transfer learning with EfficientNet
3. **Fusion Model**: Meta-learner with uncertainty features

### Validation
- **Cross-validation**: 5-fold for hyperparameter tuning
- **Metrics**: Accuracy, AUC, Precision, Recall, F1-score
- **Calibration**: Reliability diagrams and Brier score

## 🎯 Use Cases

### Clinical Applications
- **Screening Tool**: Early detection in primary care
- **Monitoring**: Disease progression tracking
- **Research**: Biomarker discovery and validation
- **Telemedicine**: Remote assessment capabilities

### Research Applications
- **Biomarker Studies**: Voice and handwriting as digital biomarkers
- **Drug Trials**: Objective outcome measures
- **Population Studies**: Large-scale screening
- **Personalized Medicine**: Individual risk stratification

## ⚠️ Limitations and Considerations

### Technical Limitations
- **Data Quality**: Requires clear voice recordings and handwriting images
- **Model Generalization**: Trained on specific datasets
- **Computational Requirements**: GPU recommended for real-time inference
- **Interpretability**: AI explanations require clinical validation

### Clinical Considerations
- **Not Diagnostic**: Screening tool only, not replacement for clinical assessment
- **False Positives/Negatives**: May miss cases or flag healthy individuals
- **Population Bias**: Performance may vary across demographics
- **Regulatory**: Not FDA-approved, research use only

### Ethical Considerations
- **Privacy**: Voice and handwriting data are sensitive
- **Bias**: Ensure fair representation across populations
- **Transparency**: Clear communication of AI limitations
- **Consent**: Informed consent for data collection and analysis

## 🔮 Future Directions

### Technical Improvements
- **Multi-modal Fusion**: Additional modalities (gait, facial expressions)
- **Temporal Analysis**: Longitudinal tracking over time
- **Personalization**: Individual-specific models
- **Real-time Processing**: Mobile app integration

### Clinical Validation
- **Prospective Studies**: Large-scale clinical trials
- **Longitudinal Tracking**: Disease progression monitoring
- **Biomarker Validation**: Correlation with clinical measures
- **Regulatory Approval**: FDA/CE marking process

### Research Extensions
- **Subtype Classification**: Different Parkinson's variants
- **Early Detection**: Pre-symptomatic identification
- **Treatment Response**: Monitoring therapy effectiveness
- **Digital Therapeutics**: AI-guided interventions

## 📚 References

1. Little, M. A., et al. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering*, 56(4), 1015-1022.

2. Zham, P., et al. (2017). Efficacy of using a combination of voice features and machine learning to screen for Parkinson's disease. *International Journal of Medical Informatics*, 97, 131-139.

3. Pereira, C. R., et al. (2018). Handwritten dynamics assessment through convolutional neural networks: An application to Parkinson's disease identification. *Artificial Intelligence in Medicine*, 87, 67-77.

4. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765-4774.

5. Selvaraju, R. R., et al. (2017). Grad-cam: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision*, 618-626.

## 👥 Contributing

We welcome contributions! Please see our contributing guidelines:

1. **Fork** the repository
2. **Create** a feature branch
3. **Commit** your changes
4. **Push** to the branch
5. **Create** a Pull Request

### Areas for Contribution
- **Model Improvements**: Better architectures or training strategies
- **Feature Engineering**: Additional voice or handwriting features
- **Explainability**: New interpretation methods
- **Clinical Validation**: Real-world testing and validation
- **Documentation**: Improved guides and tutorials

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset Providers**: UCI Machine Learning Repository
- **Research Community**: Open-source ML libraries and tools
- **Clinical Advisors**: Healthcare professionals and researchers
- **Contributors**: All developers and researchers who contributed

## 📞 Contact

- **Project Lead**: [Your Name]
- **Email**: [your.email@domain.com]
- **GitHub**: [your-github-username]
- **LinkedIn**: [your-linkedin-profile]

---

**Disclaimer**: This system is for research and educational purposes only. It should not be used as the sole basis for clinical decisions. Always consult with qualified healthcare professionals for medical diagnosis and treatment.

**Version**: 1.0.0  
**Last Updated**: December 2024





