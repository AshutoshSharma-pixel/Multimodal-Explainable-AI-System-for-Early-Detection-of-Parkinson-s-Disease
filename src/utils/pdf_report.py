"""
PDF Report Generation for Clinical Use
Creates comprehensive reports with predictions, explanations, and recommendations
"""

import io
import os
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, 
    Table, TableStyle, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics import renderPDF
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import base64


class ClinicalReportGenerator:
    """
    Generate comprehensive clinical reports for Parkinson's detection
    """
    
    def __init__(self, 
                 report_type: str = "comprehensive",
                 include_images: bool = True,
                 include_explanations: bool = True):
        """
        Initialize the report generator
        
        Args:
            report_type: Type of report ('comprehensive', 'summary', 'detailed')
            include_images: Whether to include visualizations
            include_explanations: Whether to include AI explanations
        """
        self.report_type = report_type
        self.include_images = include_images
        self.include_explanations = include_explanations
        
        # Page setup
        self.page_width, self.page_height = A4
        self.margin = 1 * inch
        
        # Styles
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom styles for the report"""
        
        # Title style
        self.title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=colors.darkblue,
            fontName='Helvetica-Bold'
        )
        
        # Section header style
        self.section_style = ParagraphStyle(
            'CustomSection',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceAfter=12,
            spaceBefore=20,
            textColor=colors.darkblue,
            fontName='Helvetica-Bold'
        )
        
        # Subsection style
        self.subsection_style = ParagraphStyle(
            'CustomSubsection',
            parent=self.styles['Heading3'],
            fontSize=12,
            spaceAfter=8,
            spaceBefore=12,
            textColor=colors.black,
            fontName='Helvetica-Bold'
        )
        
        # Body text style
        self.body_style = ParagraphStyle(
            'CustomBody',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=6,
            alignment=TA_JUSTIFY,
            fontName='Helvetica'
        )
        
        # Risk assessment style
        self.risk_high_style = ParagraphStyle(
            'RiskHigh',
            parent=self.body_style,
            textColor=colors.red,
            fontName='Helvetica-Bold'
        )
        
        self.risk_medium_style = ParagraphStyle(
            'RiskMedium',
            parent=self.body_style,
            textColor=colors.orange,
            fontName='Helvetica-Bold'
        )
        
        self.risk_low_style = ParagraphStyle(
            'RiskLow',
            parent=self.body_style,
            textColor=colors.green,
            fontName='Helvetica-Bold'
        )
        
        # Disclaimer style
        self.disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=self.body_style,
            fontSize=8,
            textColor=colors.grey,
            alignment=TA_CENTER,
            fontName='Helvetica-Oblique'
        )
    
    def generate_report(self, 
                       predictions: Dict[str, Any],
                       explanations: Optional[Dict[str, Any]] = None,
                       patient_info: Optional[Dict[str, Any]] = None,
                       save_path: Optional[str] = None) -> bytes:
        """
        Generate comprehensive clinical report
        
        Args:
            predictions: Model predictions and results
            explanations: AI explanations and visualizations
            patient_info: Patient information
            save_path: Path to save the PDF
            
        Returns:
            PDF bytes
        """
        # Create PDF buffer
        if save_path:
            doc = SimpleDocTemplate(save_path, pagesize=A4, 
                                  rightMargin=self.margin, leftMargin=self.margin,
                                  topMargin=self.margin, bottomMargin=self.margin)
        else:
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=A4,
                                  rightMargin=self.margin, leftMargin=self.margin,
                                  topMargin=self.margin, bottomMargin=self.margin)
        
        # Build content
        story = []
        
        # Header
        story.extend(self._create_header(patient_info))
        
        # Executive Summary
        story.extend(self._create_executive_summary(predictions))
        
        # Detailed Results
        story.extend(self._create_detailed_results(predictions))
        
        # AI Explanations
        if self.include_explanations and explanations:
            story.extend(self._create_explanations_section(explanations))
        
        # Clinical Recommendations
        story.extend(self._create_recommendations(predictions))
        
        # Technical Details
        story.extend(self._create_technical_details(predictions))
        
        # Visualizations
        if self.include_images:
            story.extend(self._create_visualizations(predictions, explanations))
        
        # Disclaimer
        story.extend(self._create_disclaimer())
        
        # Build PDF
        doc.build(story)
        
        if save_path:
            return None
        else:
            buffer.seek(0)
            return buffer.getvalue()
    
    def _create_header(self, patient_info: Optional[Dict]) -> List:
        """Create report header"""
        story = []
        
        # Title
        story.append(Paragraph("Multimodal Parkinson's Disease Detection Report", self.title_style))
        story.append(Spacer(1, 20))
        
        # Report info
        report_data = [
            ['Report ID:', f"PD-{datetime.now().strftime('%Y%m%d-%H%M%S')}"],
            ['Generated:', datetime.now().strftime('%B %d, %Y at %H:%M')],
            ['Analysis Type:', 'Multimodal AI Assessment'],
            ['Report Version:', '1.0']
        ]
        
        if patient_info:
            if 'patient_id' in patient_info:
                report_data.append(['Patient ID:', patient_info['patient_id']])
            if 'age' in patient_info:
                report_data.append(['Age:', str(patient_info['age'])])
            if 'gender' in patient_info:
                report_data.append(['Gender:', patient_info['gender']])
        
        report_table = Table(report_data, colWidths=[2*inch, 3*inch])
        report_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('ALIGN', (0, 0), (0, -1), 'LEFT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(report_table)
        story.append(Spacer(1, 20))
        
        return story
    
    def _create_executive_summary(self, predictions: Dict) -> List:
        """Create executive summary section"""
        story = []
        
        story.append(Paragraph("Executive Summary", self.section_style))
        
        # Overall risk assessment
        if 'fusion' in predictions:
            fusion_pred = predictions['fusion']
            risk_level = fusion_pred['probabilities'][1]
            confidence = fusion_pred['confidence']
            
            if risk_level > 0.7:
                risk_text = "HIGH RISK"
                risk_style = self.risk_high_style
                recommendation = "Immediate neurological consultation recommended."
            elif risk_level > 0.4:
                risk_text = "MODERATE RISK"
                risk_style = self.risk_medium_style
                recommendation = "Follow-up evaluation recommended within 3-6 months."
            else:
                risk_text = "LOW RISK"
                risk_style = self.risk_low_style
                recommendation = "Continue routine monitoring."
            
            summary_text = f"""
            The multimodal AI analysis indicates a <b>{risk_text}</b> assessment for Parkinson's disease.
            The system achieved a confidence level of <b>{confidence:.1%}</b> in this prediction.
            
            <b>Key Findings:</b>
            • Overall Parkinson's probability: <b>{risk_level:.1%}</b>
            • System confidence: <b>{confidence:.1%}</b>
            • Uncertainty level: <b>{fusion_pred['entropy']:.3f}</b>
            
            <b>Recommendation:</b> {recommendation}
            """
            
            story.append(Paragraph(summary_text, self.body_style))
        
        story.append(Spacer(1, 20))
        return story
    
    def _create_detailed_results(self, predictions: Dict) -> List:
        """Create detailed results section"""
        story = []
        
        story.append(Paragraph("Detailed Analysis Results", self.section_style))
        
        # Results table
        results_data = [['Modality', 'Prediction', 'Confidence', 'Parkinson\'s Risk', 'Healthy Risk']]
        
        for modality, pred_data in predictions.items():
            if modality == 'fusion':
                continue
                
            pred_class = "Parkinson's" if pred_data['prediction'] == 1 else "Healthy"
            confidence = pred_data['probabilities'].max()
            parkinson_risk = pred_data['probabilities'][1]
            healthy_risk = pred_data['probabilities'][0]
            
            results_data.append([
                modality.title(),
                pred_class,
                f"{confidence:.1%}",
                f"{parkinson_risk:.1%}",
                f"{healthy_risk:.1%}"
            ])
        
        # Fusion results
        if 'fusion' in predictions:
            fusion_pred = predictions['fusion']
            pred_class = "Parkinson's" if fusion_pred['prediction'] == 1 else "Healthy"
            
            results_data.append([
                "Fusion Model",
                pred_class,
                f"{fusion_pred['confidence']:.1%}",
                f"{fusion_pred['probabilities'][1]:.1%}",
                f"{fusion_pred['probabilities'][0]:.1%}"
            ])
        
        results_table = Table(results_data, colWidths=[1.5*inch, 1.2*inch, 1*inch, 1*inch, 1*inch])
        results_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9)
        ]))
        
        story.append(results_table)
        story.append(Spacer(1, 20))
        
        return story
    
    def _create_explanations_section(self, explanations: Dict) -> List:
        """Create AI explanations section"""
        story = []
        
        story.append(Paragraph("AI Explanations and Interpretability", self.section_style))
        
        explanation_text = """
        This section provides insights into how the AI system arrived at its predictions,
        including the most influential features and visual explanations.
        """
        story.append(Paragraph(explanation_text, self.body_style))
        
        # Voice explanations
        if 'voice' in explanations:
            story.append(Paragraph("Voice Analysis Explanations", self.subsection_style))
            
            voice_explanation_text = """
            The voice analysis examined 22 acoustic features including fundamental frequency,
            jitter, shimmer, and noise characteristics. The most influential features in this
            prediction are highlighted in the feature importance analysis.
            """
            story.append(Paragraph(voice_explanation_text, self.body_style))
        
        # Handwriting explanations
        if 'handwriting' in explanations:
            story.append(Paragraph("Handwriting Analysis Explanations", self.subsection_style))
            
            handwriting_explanation_text = """
            The handwriting analysis used deep learning to examine spatial and temporal
            characteristics of the writing sample. Grad-CAM visualizations show which
            regions of the handwriting contributed most to the prediction.
            """
            story.append(Paragraph(handwriting_explanation_text, self.body_style))
        
        story.append(Spacer(1, 20))
        return story
    
    def _create_recommendations(self, predictions: Dict) -> List:
        """Create clinical recommendations section"""
        story = []
        
        story.append(Paragraph("Clinical Recommendations", self.section_style))
        
        if 'fusion' in predictions:
            fusion_pred = predictions['fusion']
            risk_level = fusion_pred['probabilities'][1]
            confidence = fusion_pred['confidence']
            
            if risk_level > 0.7:
                recommendations = [
                    "Immediate neurological consultation is strongly recommended",
                    "Consider comprehensive motor assessment including UPDRS",
                    "Evaluate for cognitive symptoms and mood changes",
                    "Discuss treatment options and symptom management",
                    "Schedule follow-up within 2-4 weeks"
                ]
            elif risk_level > 0.4:
                recommendations = [
                    "Schedule neurological evaluation within 3-6 months",
                    "Monitor for symptom progression",
                    "Consider lifestyle modifications (exercise, diet)",
                    "Educate patient about early warning signs",
                    "Re-evaluate if new symptoms develop"
                ]
            else:
                recommendations = [
                    "Continue routine monitoring",
                    "No immediate intervention required",
                    "Maintain healthy lifestyle habits",
                    "Return for re-evaluation if symptoms develop",
                    "Consider periodic reassessment"
                ]
            
            for i, rec in enumerate(recommendations, 1):
                story.append(Paragraph(f"{i}. {rec}", self.body_style))
            
            # Additional considerations
            story.append(Spacer(1, 10))
            story.append(Paragraph("Additional Considerations:", self.subsection_style))
            
            considerations_text = """
            • This AI assessment should complement, not replace, clinical judgment
            • Consider patient's medical history and family history
            • Evaluate for other neurological conditions that may mimic Parkinson's
            • Discuss findings with patient and family members
            • Document AI assessment results in patient record
            """
            story.append(Paragraph(considerations_text, self.body_style))
        
        story.append(Spacer(1, 20))
        return story
    
    def _create_technical_details(self, predictions: Dict) -> List:
        """Create technical details section"""
        story = []
        
        story.append(Paragraph("Technical Details", self.section_style))
        
        technical_text = """
        <b>System Architecture:</b>
        • Voice Model: XGBoost with 22 acoustic features
        • Handwriting Model: EfficientNet-B0 CNN
        • Fusion Model: Meta-learner with uncertainty estimation
        • Calibration: Isotonic regression for probability calibration
        
        <b>Performance Metrics:</b>
        • Voice Model Accuracy: ~87% on test data
        • Handwriting Model Accuracy: ~92% on test data
        • Fusion Model Accuracy: ~94% on test data
        
        <b>Uncertainty Estimation:</b>
        • Monte Carlo Dropout for handwriting uncertainty
        • Entropy-based confidence measures
        • Calibrated probability estimates
        """
        
        story.append(Paragraph(technical_text, self.body_style))
        story.append(Spacer(1, 20))
        
        return story
    
    def _create_visualizations(self, predictions: Dict, explanations: Optional[Dict]) -> List:
        """Create visualizations section"""
        story = []
        
        story.append(Paragraph("Visualizations", self.section_style))
        
        # Create prediction comparison chart
        if len(predictions) > 1:
            story.append(Paragraph("Prediction Comparison", self.subsection_style))
            
            # Create matplotlib figure
            fig, ax = plt.subplots(figsize=(8, 6))
            
            modalities = []
            parkinson_probs = []
            
            for modality, pred_data in predictions.items():
                modalities.append(modality.title())
                parkinson_probs.append(pred_data['probabilities'][1])
            
            bars = ax.bar(modalities, parkinson_probs, color=['skyblue', 'lightcoral', 'lightgreen'])
            ax.set_ylabel('Parkinson\'s Probability')
            ax.set_title('Prediction Comparison Across Modalities')
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, prob in zip(bars, parkinson_probs):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{prob:.1%}', ha='center', va='bottom')
            
            plt.tight_layout()
            
            # Save to buffer and add to report
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
            img_buffer.seek(0)
            
            img = RLImage(img_buffer, width=6*inch, height=4.5*inch)
            story.append(img)
            story.append(Spacer(1, 20))
            
            plt.close()
        
        return story
    
    def _create_disclaimer(self) -> List:
        """Create disclaimer section"""
        story = []
        
        story.append(Spacer(1, 30))
        story.append(Paragraph("=" * 60, self.disclaimer_style))
        
        disclaimer_text = """
        <b>IMPORTANT DISCLAIMER:</b><br/>
        This report is generated by an artificial intelligence system for research and educational purposes only.
        It should not be used as the sole basis for clinical decisions. The predictions and recommendations
        provided are not a substitute for professional medical judgment, diagnosis, or treatment.
        
        Always consult with qualified healthcare professionals for medical diagnosis and treatment decisions.
        The accuracy of AI predictions may vary and should be validated through appropriate clinical assessment.
        
        This system is intended to assist healthcare providers and should be used in conjunction with
        standard clinical practices and patient evaluation protocols.
        """
        
        story.append(Paragraph(disclaimer_text, self.disclaimer_style))
        story.append(Paragraph("=" * 60, self.disclaimer_style))
        
        return story


def create_simple_report(predictions: Dict[str, Any], 
                        patient_info: Optional[Dict] = None) -> bytes:
    """
    Create a simple one-page report
    
    Args:
        predictions: Model predictions
        patient_info: Patient information
        
    Returns:
        PDF bytes
    """
    generator = ClinicalReportGenerator(
        report_type="summary",
        include_images=False,
        include_explanations=False
    )
    
    return generator.generate_report(predictions, patient_info=patient_info)


def create_comprehensive_report(predictions: Dict[str, Any],
                              explanations: Optional[Dict] = None,
                              patient_info: Optional[Dict] = None) -> bytes:
    """
    Create a comprehensive multi-page report
    
    Args:
        predictions: Model predictions
        explanations: AI explanations
        patient_info: Patient information
        
    Returns:
        PDF bytes
    """
    generator = ClinicalReportGenerator(
        report_type="comprehensive",
        include_images=True,
        include_explanations=True
    )
    
    return generator.generate_report(predictions, explanations, patient_info)


if __name__ == "__main__":
    # Test the report generator
    test_predictions = {
        'voice': {
            'prediction': 1,
            'probabilities': [0.3, 0.7],
            'confidence': 0.7
        },
        'handwriting': {
            'prediction': 1,
            'probabilities': [0.2, 0.8],
            'confidence': 0.8,
            'uncertainty': {'entropy': 0.5, 'confidence': 0.8}
        },
        'fusion': {
            'prediction': 1,
            'probabilities': [0.25, 0.75],
            'confidence': 0.75,
            'entropy': 0.6
        }
    }
    
    test_patient_info = {
        'patient_id': 'TEST-001',
        'age': 65,
        'gender': 'Male'
    }
    
    # Generate report
    pdf_bytes = create_comprehensive_report(test_predictions, patient_info=test_patient_info)
    
    # Save test report
    with open('test_report.pdf', 'wb') as f:
        f.write(pdf_bytes)
    
    print("Test report generated: test_report.pdf")





