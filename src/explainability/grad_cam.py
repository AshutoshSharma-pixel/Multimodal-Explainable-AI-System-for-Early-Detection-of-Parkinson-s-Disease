 """
Grad-CAM implementation for handwriting model explainability
Provides visual explanations for CNN predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import Dict, Tuple, Optional, List
from PIL import Image
import os


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) implementation
    """
    
    def __init__(self, model: nn.Module, target_layer: str = 'backbone.layer4.2.conv3'):
        """
        Initialize Grad-CAM
        
        Args:
            model: The CNN model
            target_layer: Name of the target layer for Grad-CAM
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        # Find the target layer
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break
        
        if target_module is None:
            raise ValueError(f"Target layer '{self.target_layer}' not found in model")
        
        # Register hooks
        self.hooks.append(target_module.register_forward_hook(forward_hook))
        self.hooks.append(target_module.register_backward_hook(backward_hook))
    
    def remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            class_idx: Class index for which to generate CAM (if None, uses predicted class)
            
        Returns:
            Grad-CAM heatmap as numpy array
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(output['logits'], dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output['logits'][0, class_idx].backward(retain_graph=True)
        
        # Generate CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        # Apply ReLU and normalize
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def overlay_heatmap(self, 
                       original_image: np.ndarray, 
                       cam: np.ndarray, 
                       alpha: float = 0.4) -> np.ndarray:
        """
        Overlay heatmap on original image
        
        Args:
            original_image: Original image as numpy array (H, W, C)
            cam: Grad-CAM heatmap (H, W)
            alpha: Transparency factor for heatmap
            
        Returns:
            Overlaid image
        """
        # Resize CAM to match original image
        cam_resized = cv2.resize(cam, (original_image.shape[1], original_image.shape[0]))
        
        # Convert to 3-channel heatmap
        heatmap = cm.jet(cam_resized)[:, :, :3]  # Remove alpha channel
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Overlay
        overlaid = cv2.addWeighted(original_image, 1-alpha, heatmap, alpha, 0)
        
        return overlaid
    
    def visualize(self, 
                 input_tensor: torch.Tensor, 
                 original_image: np.ndarray,
                 class_names: List[str] = ['Healthy', 'Parkinson\'s'],
                 save_path: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Generate comprehensive Grad-CAM visualization
        
        Args:
            input_tensor: Input image tensor
            original_image: Original image as numpy array
            class_names: List of class names
            save_path: Path to save the visualization
            
        Returns:
            Dictionary containing different visualizations
        """
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = output['probabilities'][0]
            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item()
        
        # Generate CAM for predicted class
        cam_predicted = self.generate_cam(input_tensor, predicted_class)
        
        # Generate CAM for both classes
        cams = {}
        for class_idx, class_name in enumerate(class_names):
            cams[class_name] = self.generate_cam(input_tensor, class_idx)
        
        # Create visualizations
        visualizations = {}
        
        # Original image
        visualizations['original'] = original_image
        
        # Heatmaps for each class
        for class_name, cam in cams.items():
            visualizations[f'heatmap_{class_name}'] = cam
        
        # Overlaid images
        for class_name, cam in cams.items():
            visualizations[f'overlay_{class_name}'] = self.overlay_heatmap(original_image, cam)
        
        # Prediction info
        visualizations['prediction_info'] = {
            'predicted_class': predicted_class,
            'predicted_class_name': class_names[predicted_class],
            'confidence': confidence,
            'probabilities': probabilities.cpu().numpy()
        }
        
        # Save if path provided
        if save_path:
            self._save_visualization(visualizations, save_path)
        
        return visualizations
    
    def _save_visualization(self, visualizations: Dict, save_path: str):
        """Save visualization to file"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Grad-CAM Visualization for Handwriting Analysis', fontsize=16)
        
        # Original image
        axes[0, 0].imshow(visualizations['original'])
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Heatmaps
        axes[0, 1].imshow(visualizations['heatmap_Healthy'], cmap='jet')
        axes[0, 1].set_title('Grad-CAM: Healthy')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(visualizations['heatmap_Parkinson\'s'], cmap='jet')
        axes[0, 2].set_title('Grad-CAM: Parkinson\'s')
        axes[0, 2].axis('off')
        
        # Overlays
        axes[1, 0].imshow(visualizations['overlay_Healthy'])
        axes[1, 0].set_title('Overlay: Healthy')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(visualizations['overlay_Parkinson\'s'])
        axes[1, 1].set_title('Overlay: Parkinson\'s')
        axes[1, 1].axis('off')
        
        # Prediction info
        pred_info = visualizations['prediction_info']
        info_text = f"""
        Predicted: {pred_info['predicted_class_name']}
        Confidence: {pred_info['confidence']:.3f}
        Probabilities:
        - Healthy: {pred_info['probabilities'][0]:.3f}
        - Parkinson's: {pred_info['probabilities'][1]:.3f}
        """
        axes[1, 2].text(0.1, 0.5, info_text, fontsize=12, 
                        verticalalignment='center', transform=axes[1, 2].transAxes)
        axes[1, 2].set_title('Prediction Info')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


class HandwritingExplainer:
    """
    High-level interface for handwriting model explainability
    """
    
    def __init__(self, model: nn.Module, processor):
        """
        Initialize the explainer
        
        Args:
            model: Trained handwriting model
            processor: Data processor for images
        """
        self.model = model
        self.processor = processor
        self.gradcam = GradCAM(model)
    
    def explain_prediction(self, 
                          image_path: str, 
                          save_path: Optional[str] = None) -> Dict:
        """
        Explain a prediction for a handwriting image
        
        Args:
            image_path: Path to the handwriting image
            save_path: Path to save the explanation visualization
            
        Returns:
            Dictionary containing explanation results
        """
        # Load and preprocess image
        original_image = np.array(Image.open(image_path).convert('RGB'))
        input_tensor = self.processor.preprocess_image(image_path).unsqueeze(0)
        
        # Generate visualization
        visualizations = self.gradcam.visualize(
            input_tensor, 
            original_image, 
            save_path=save_path
        )
        
        return visualizations
    
    def batch_explain(self, 
                     image_paths: List[str], 
                     output_dir: str) -> List[Dict]:
        """
        Explain predictions for a batch of images
        
        Args:
            image_paths: List of image paths
            output_dir: Directory to save explanations
            
        Returns:
            List of explanation results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        explanations = []
        for i, image_path in enumerate(image_paths):
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)
            save_path = os.path.join(output_dir, f"{name}_explanation.png")
            
            explanation = self.explain_prediction(image_path, save_path)
            explanations.append({
                'image_path': image_path,
                'explanation_path': save_path,
                'results': explanation
            })
        
        return explanations
    
    def cleanup(self):
        """Clean up resources"""
        self.gradcam.remove_hooks()


def create_handwriting_explainer(model: nn.Module, processor) -> HandwritingExplainer:
    """
    Factory function to create a handwriting explainer
    
    Args:
        model: Trained handwriting model
        processor: Data processor
        
    Returns:
        HandwritingExplainer instance
    """
    return HandwritingExplainer(model, processor)


if __name__ == "__main__":
    # Test the Grad-CAM implementation
    from src.models.handwriting_model import HandwritingCNN, HandwritingDataProcessor
    
    # Create model and processor
    model = HandwritingCNN()
    processor = HandwritingDataProcessor()
    
    # Create explainer
    explainer = create_handwriting_explainer(model, processor)
    
    print("Grad-CAM implementation ready!")
    print("Use explainer.explain_prediction(image_path) to get explanations")
