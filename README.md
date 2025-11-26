# histopathology_image_analysis

Hybrid CNN-ViT architecture for histopathology image classification.
    
**Architecture:**

- CNN backbone: Multi-scale feature extraction with CBAM attention 
- Vision Transformer: Global context modeling with self-attention 
- Fusion: Combines local CNN features with global transformer features
- Classification head: Final prediction with dropout regularization
    
**Key Features:**
- Multi-scale convolutional blocks for local texture patterns
- CBAM attention for channel and spatial feature refinement
- Vision Transformer blocks for long-range dependencies
- Hybrid feature fusion for comprehensive tissue analysis
