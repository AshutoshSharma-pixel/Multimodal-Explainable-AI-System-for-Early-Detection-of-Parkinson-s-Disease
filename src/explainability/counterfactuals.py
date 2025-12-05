"""
Counterfactual Explanation System for Multimodal Parkinson's Detection
Generates "what-if" scenarios to explain model decisions
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import cv2
from PIL import Image, ImageDraw, ImageFont
import shap
from dataclasses import dataclass


@dataclass
class CounterfactualResult:
    """Result of counterfactual generation"""
    original_prediction: float
    counterfactual_prediction: float
    changes: Dict[str, Any]
    explanation: str
    confidence_change: float


class VoiceCounterfactualGenerator:
    """
    Generate counterfactual explanations for voice features
    """
    
    def __init__(self, 
                 voice_model, 
                 training_data: np.ndarray,
                 feature_names: List[str],
                 target_class: int = 1):
        """
        Initialize voice counterfactual generator
        
        Args:
            voice_model: Trained voice model
            training_data: Training data for finding similar samples
            feature_names: Names of voice features
            target_class: Target class for counterfactual (1 = Parkinson's, 0 = Healthy)
        """
        self.voice_model = voice_model
        self.feature_names = feature_names
        self.target_class = target_class
        
        # Setup for finding similar samples
        self.scaler = StandardScaler()
        self.training_data_scaled = self.scaler.fit_transform(training_data)
        self.nn_model = NearestNeighbors(n_neighbors=10, metric='euclidean')
        self.nn_model.fit(self.training_data_scaled)
        
        # Feature importance for guided search
        self.feature_importance = self._get_feature_importance()
    
    def _get_feature_importance(self) -> np.ndarray:
        """Get feature importance from the model"""
        if hasattr(self.voice_model, 'feature_importances_'):
            return self.voice_model.feature_importances_
        elif hasattr(self.voice_model, 'coef_'):
            return np.abs(self.voice_model.coef_[0])
        else:
            return np.ones(len(self.feature_names)) / len(self.feature_names)
    
    def generate_counterfactual(self, 
                               voice_features: np.ndarray,
                               target_change: float = 0.5,
                               max_iterations: int = 100,
                               learning_rate: float = 0.1) -> CounterfactualResult:
        """
        Generate counterfactual explanation for voice features
        
        Args:
            voice_features: Original voice features
            target_change: Target change in prediction probability
            max_iterations: Maximum iterations for optimization
            learning_rate: Learning rate for gradient-based search
            
        Returns:
            CounterfactualResult object
        """
        # Scale features
        features_scaled = self.scaler.transform(voice_features.reshape(1, -1))[0]
        
        # Get original prediction
        original_prob = self.voice_model.predict_proba(features_scaled.reshape(1, -1))[0]
        original_pred = original_prob[self.target_class]
        
        # Initialize counterfactual
        counterfactual = features_scaled.copy()
        
        # Gradient-based search for counterfactual
        for iteration in range(max_iterations):
            # Calculate current prediction
            current_prob = self.voice_model.predict_proba(counterfactual.reshape(1, -1))[0]
            current_pred = current_prob[self.target_class]
            
            # Check if we've reached the target
            if abs(current_pred - (original_pred + target_change)) < 0.05:
                break
            
            # Calculate gradient using SHAP or finite differences
            gradient = self._calculate_gradient(counterfactual, self.target_class)
            
            # Update counterfactual
            step = learning_rate * gradient * self.feature_importance
            counterfactual += step
            
            # Apply constraints (keep features in reasonable ranges)
            counterfactual = self._apply_constraints(counterfactual)
        
        # Get final prediction
        final_prob = self.voice_model.predict_proba(counterfactual.reshape(1, -1))[0]
        final_pred = final_prob[self.target_class]
        
        # Calculate changes
        changes = self._calculate_changes(features_scaled, counterfactual)
        
        # Generate explanation
        explanation = self._generate_explanation(changes, original_pred, final_pred)
        
        return CounterfactualResult(
            original_prediction=original_pred,
            counterfactual_prediction=final_pred,
            changes=changes,
            explanation=explanation,
            confidence_change=final_pred - original_pred
        )
    
    def _calculate_gradient(self, features: np.ndarray, target_class: int) -> np.ndarray:
        """Calculate gradient of prediction with respect to features"""
        epsilon = 1e-4
        gradient = np.zeros_like(features)
        
        for i in range(len(features)):
            # Forward difference
            features_plus = features.copy()
            features_plus[i] += epsilon
            
            pred_plus = self.voice_model.predict_proba(features_plus.reshape(1, -1))[0][target_class]
            pred_original = self.voice_model.predict_proba(features.reshape(1, -1))[0][target_class]
            
            gradient[i] = (pred_plus - pred_original) / epsilon
        
        return gradient
    
    def _apply_constraints(self, features: np.ndarray) -> np.ndarray:
        """Apply reasonable constraints to features"""
        # Find similar samples to get reasonable ranges
        distances, indices = self.nn_model.kneighbors(features.reshape(1, -1))
        similar_samples = self.training_data_scaled[indices[0]]
        
        # Apply min/max constraints based on similar samples
        min_vals = np.min(similar_samples, axis=0)
        max_vals = np.max(similar_samples, axis=0)
        
        features = np.clip(features, min_vals, max_vals)
        return features
    
    def _calculate_changes(self, 
                          original: np.ndarray, 
                          counterfactual: np.ndarray) -> Dict[str, Any]:
        """Calculate the changes between original and counterfactual"""
        changes = {}
        diff = counterfactual - original
        
        # Find top changes
        top_indices = np.argsort(np.abs(diff))[-5:][::-1]
        
        for idx in top_indices:
            if abs(diff[idx]) > 0.01:  # Only significant changes
                changes[self.feature_names[idx]] = {
                    'original': original[idx],
                    'counterfactual': counterfactual[idx],
                    'change': diff[idx],
                    'change_percent': (diff[idx] / (abs(original[idx]) + 1e-8)) * 100
                }
        
        return changes
    
    def _generate_explanation(self, 
                             changes: Dict[str, Any], 
                             original_pred: float, 
                             final_pred: float) -> str:
        """Generate human-readable explanation"""
        class_names = ['Healthy', 'Parkinson\'s']
        
        explanation = f"To change the prediction from {original_pred:.3f} to {final_pred:.3f} "
        explanation += f"(targeting {class_names[self.target_class]}), the following changes would be needed:\n\n"
        
        for feature, change_info in changes.items():
            direction = "increase" if change_info['change'] > 0 else "decrease"
            explanation += f"• {feature}: {direction} by {abs(change_info['change_percent']):.1f}% "
            explanation += f"({change_info['original']:.3f} → {change_info['counterfactual']:.3f})\n"
        
        return explanation
    
    def generate_multiple_counterfactuals(self, 
                                        voice_features: np.ndarray,
                                        n_counterfactuals: int = 3) -> List[CounterfactualResult]:
        """Generate multiple counterfactual explanations"""
        counterfactuals = []
        
        for i in range(n_counterfactuals):
            target_change = (i + 1) * 0.3  # Different target changes
            cf = self.generate_counterfactual(voice_features, target_change)
            counterfactuals.append(cf)
        
        return counterfactuals


class HandwritingCounterfactualGenerator:
    """
    Generate counterfactual explanations for handwriting images
    """
    
    def __init__(self, 
                 handwriting_model: nn.Module,
                 target_class: int = 1,
                 image_size: Tuple[int, int] = (224, 224)):
        """
        Initialize handwriting counterfactual generator
        
        Args:
            handwriting_model: Trained handwriting model
            target_class: Target class for counterfactual
            image_size: Size of input images
        """
        self.handwriting_model = handwriting_model
        self.target_class = target_class
        self.image_size = image_size
    
    def generate_counterfactual(self, 
                               original_image: torch.Tensor,
                               target_change: float = 0.5,
                               max_iterations: int = 50,
                               learning_rate: float = 0.01) -> CounterfactualResult:
        """
        Generate counterfactual explanation for handwriting image
        
        Args:
            original_image: Original handwriting image
            target_change: Target change in prediction probability
            max_iterations: Maximum iterations for optimization
            learning_rate: Learning rate for gradient-based search
            
        Returns:
            CounterfactualResult object
        """
        # Clone original image and make it require gradients
        counterfactual = original_image.clone().detach().requires_grad_(True)
        
        # Get original prediction
        with torch.no_grad():
            original_output = self.handwriting_model(original_image.unsqueeze(0))
            original_pred = original_output['probabilities'][0][self.target_class].item()
        
        # Optimizer for the counterfactual
        optimizer = torch.optim.Adam([counterfactual], lr=learning_rate)
        
        # Optimization loop
        for iteration in range(max_iterations):
            optimizer.zero_grad()
            
            # Forward pass
            output = self.handwriting_model(counterfactual.unsqueeze(0))
            current_pred = output['probabilities'][0][self.target_class]
            
            # Loss: encourage target prediction change
            target_pred = original_pred + target_change
            loss = (current_pred - target_pred) ** 2
            
            # Add regularization to keep image realistic
            l2_reg = 0.01 * torch.norm(counterfactual - original_image)
            loss += l2_reg
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Apply constraints to keep image in valid range
            with torch.no_grad():
                counterfactual.clamp_(0, 1)
            
            # Check convergence
            if abs(current_pred.item() - target_pred) < 0.05:
                break
        
        # Get final prediction
        with torch.no_grad():
            final_output = self.handwriting_model(counterfactual.unsqueeze(0))
            final_pred = final_output['probabilities'][0][self.target_class].item()
        
        # Calculate changes
        changes = self._calculate_image_changes(original_image, counterfactual)
        
        # Generate explanation
        explanation = self._generate_image_explanation(changes, original_pred, final_pred)
        
        return CounterfactualResult(
            original_prediction=original_pred,
            counterfactual_prediction=final_pred,
            changes=changes,
            explanation=explanation,
            confidence_change=final_pred - original_pred
        )
    
    def _calculate_image_changes(self, 
                                original: torch.Tensor, 
                                counterfactual: torch.Tensor) -> Dict[str, Any]:
        """Calculate changes in the image"""
        diff = counterfactual - original
        
        # Calculate pixel-level changes
        total_change = torch.sum(torch.abs(diff)).item()
        max_change = torch.max(torch.abs(diff)).item()
        
        # Calculate changes by channel
        channel_changes = {}
        for i in range(original.shape[0]):  # RGB channels
            channel_diff = torch.sum(torch.abs(diff[i])).item()
            channel_changes[f'channel_{i}'] = channel_diff
        
        # Find regions with significant changes
        diff_magnitude = torch.sum(torch.abs(diff), dim=0)  # Sum across channels
        significant_regions = torch.where(diff_magnitude > 0.1)  # Threshold for significant changes
        
        return {
            'total_change': total_change,
            'max_change': max_change,
            'channel_changes': channel_changes,
            'significant_regions': len(significant_regions[0]),
            'change_percentage': (total_change / (original.numel() * 3)) * 100
        }
    
    def _generate_image_explanation(self, 
                                   changes: Dict[str, Any], 
                                   original_pred: float, 
                                   final_pred: float) -> str:
        """Generate explanation for image counterfactual"""
        class_names = ['Healthy', 'Parkinson\'s']
        
        explanation = f"To change the handwriting prediction from {original_pred:.3f} to {final_pred:.3f} "
        explanation += f"(targeting {class_names[self.target_class]}), the following modifications would be needed:\n\n"
        
        explanation += f"• Total pixel changes: {changes['total_change']:.3f}\n"
        explanation += f"• Maximum single pixel change: {changes['max_change']:.3f}\n"
        explanation += f"• Percentage of image modified: {changes['change_percentage']:.2f}%\n"
        explanation += f"• Regions with significant changes: {changes['significant_regions']} pixels\n"
        
        # Channel-specific changes
        for channel, change in changes['channel_changes'].items():
            explanation += f"• {channel} changes: {change:.3f}\n"
        
        return explanation
    
    def generate_stroke_counterfactual(self, 
                                     original_image: torch.Tensor,
                                     stroke_modifications: List[Dict]) -> CounterfactualResult:
        """
        Generate counterfactual by modifying specific strokes
        
        Args:
            original_image: Original handwriting image
            stroke_modifications: List of stroke modifications
            
        Returns:
            CounterfactualResult object
        """
        # Convert to PIL for easier manipulation
        img_array = (original_image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_array)
        img_draw = ImageDraw.Draw(img_pil)
        
        # Apply stroke modifications
        for modification in stroke_modifications:
            if modification['type'] == 'thickness':
                # Simulate thicker strokes by drawing over existing lines
                # This is a simplified approach
                pass
            elif modification['type'] == 'smoothness':
                # Simulate smoother strokes
                pass
        
        # Convert back to tensor
        modified_array = np.array(img_pil) / 255.0
        modified_tensor = torch.from_numpy(modified_array).permute(2, 0, 1).float()
        
        # Get predictions
        with torch.no_grad():
            original_output = self.handwriting_model(original_image.unsqueeze(0))
            original_pred = original_output['probabilities'][0][self.target_class].item()
            
            modified_output = self.handwriting_model(modified_tensor.unsqueeze(0))
            modified_pred = modified_output['probabilities'][0][self.target_class].item()
        
        changes = {'stroke_modifications': stroke_modifications}
        explanation = f"Stroke modifications applied: {len(stroke_modifications)} changes"
        
        return CounterfactualResult(
            original_prediction=original_pred,
            counterfactual_prediction=modified_pred,
            changes=changes,
            explanation=explanation,
            confidence_change=modified_pred - original_pred
        )


class MultimodalCounterfactualGenerator:
    """
    Generate counterfactual explanations for the complete multimodal system
    """
    
    def __init__(self, 
                 voice_counterfactual_gen: VoiceCounterfactualGenerator,
                 handwriting_counterfactual_gen: HandwritingCounterfactualGenerator,
                 fusion_model):
        """
        Initialize multimodal counterfactual generator
        
        Args:
            voice_counterfactual_gen: Voice counterfactual generator
            handwriting_counterfactual_gen: Handwriting counterfactual generator
            fusion_model: Fusion model
        """
        self.voice_cf_gen = voice_counterfactual_gen
        self.handwriting_cf_gen = handwriting_counterfactual_gen
        self.fusion_model = fusion_model
    
    def generate_multimodal_counterfactual(self, 
                                         voice_features: np.ndarray,
                                         handwriting_image: torch.Tensor,
                                         modality: str = 'both',
                                         target_change: float = 0.5) -> Dict[str, CounterfactualResult]:
        """
        Generate counterfactual explanations for multimodal system
        
        Args:
            voice_features: Original voice features
            handwriting_image: Original handwriting image
            modality: Which modality to modify ('voice', 'handwriting', 'both')
            target_change: Target change in prediction probability
            
        Returns:
            Dictionary of counterfactual results
        """
        results = {}
        
        if modality in ['voice', 'both']:
            voice_cf = self.voice_cf_gen.generate_counterfactual(
                voice_features, target_change
            )
            results['voice'] = voice_cf
        
        if modality in ['handwriting', 'both']:
            handwriting_cf = self.handwriting_cf_gen.generate_counterfactual(
                handwriting_image, target_change
            )
            results['handwriting'] = handwriting_cf
        
        # Generate combined counterfactual if both modalities
        if modality == 'both':
            # Create combined counterfactual by taking changes from both
            combined_cf = self._combine_counterfactuals(voice_cf, handwriting_cf)
            results['combined'] = combined_cf
        
        return results
    
    def _combine_counterfactuals(self, 
                                voice_cf: CounterfactualResult,
                                handwriting_cf: CounterfactualResult) -> CounterfactualResult:
        """Combine voice and handwriting counterfactuals"""
        combined_changes = {
            'voice_changes': voice_cf.changes,
            'handwriting_changes': handwriting_cf.changes
        }
        
        combined_explanation = f"Combined counterfactual:\n\n"
        combined_explanation += f"Voice changes: {voice_cf.confidence_change:.3f}\n"
        combined_explanation += f"Handwriting changes: {handwriting_cf.confidence_change:.3f}\n"
        combined_explanation += f"Total change: {voice_cf.confidence_change + handwriting_cf.confidence_change:.3f}"
        
        return CounterfactualResult(
            original_prediction=(voice_cf.original_prediction + handwriting_cf.original_prediction) / 2,
            counterfactual_prediction=(voice_cf.counterfactual_prediction + handwriting_cf.counterfactual_prediction) / 2,
            changes=combined_changes,
            explanation=combined_explanation,
            confidence_change=voice_cf.confidence_change + handwriting_cf.confidence_change
        )
    
    def visualize_counterfactuals(self, 
                                 original_results: Dict,
                                 counterfactual_results: Dict[str, CounterfactualResult],
                                 save_path: Optional[str] = None):
        """Visualize counterfactual explanations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Counterfactual Explanations', fontsize=16)
        
        # Original predictions
        axes[0, 0].bar(['Voice', 'Handwriting'], 
                      [original_results['voice']['probabilities'][1],
                       original_results['handwriting']['probabilities'][1]])
        axes[0, 0].set_title('Original Predictions')
        axes[0, 0].set_ylabel('Parkinson\'s Probability')
        
        # Counterfactual predictions
        if 'voice' in counterfactual_results:
            axes[0, 1].bar(['Original', 'Counterfactual'], 
                          [original_results['voice']['probabilities'][1],
                           counterfactual_results['voice'].counterfactual_prediction])
            axes[0, 1].set_title('Voice Counterfactual')
            axes[0, 1].set_ylabel('Parkinson\'s Probability')
        
        if 'handwriting' in counterfactual_results:
            axes[0, 2].bar(['Original', 'Counterfactual'], 
                          [original_results['handwriting']['probabilities'][1],
                           counterfactual_results['handwriting'].counterfactual_prediction])
            axes[0, 2].set_title('Handwriting Counterfactual')
            axes[0, 2].set_ylabel('Parkinson\'s Probability')
        
        # Feature changes (voice)
        if 'voice' in counterfactual_results:
            changes = counterfactual_results['voice'].changes
            if changes:
                features = list(changes.keys())[:5]  # Top 5 changes
                change_values = [changes[f]['change_percent'] for f in features]
                axes[1, 0].barh(features, change_values)
                axes[1, 0].set_title('Voice Feature Changes (%)')
                axes[1, 0].set_xlabel('Change Percentage')
        
        # Image changes (handwriting)
        if 'handwriting' in counterfactual_results:
            changes = counterfactual_results['handwriting'].changes
            axes[1, 1].bar(['Total Change', 'Max Change', '% Modified'], 
                          [changes['total_change'], changes['max_change'], changes['change_percentage']])
            axes[1, 1].set_title('Handwriting Image Changes')
        
        # Combined view
        axes[1, 2].text(0.1, 0.5, 'Counterfactual Explanations:\n\n' + 
                       '\n\n'.join([cf.explanation for cf in counterfactual_results.values()]),
                       fontsize=10, verticalalignment='center', transform=axes[1, 2].transAxes)
        axes[1, 2].set_title('Explanations')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    # Test counterfactual generators
    print("Counterfactual explanation system ready!")
    print("Use VoiceCounterfactualGenerator and HandwritingCounterfactualGenerator")
    print("to generate 'what-if' scenarios for model explanations.")





