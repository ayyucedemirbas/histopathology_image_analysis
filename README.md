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


<img width="586" height="195" alt="image" src="https://github.com/user-attachments/assets/9684b96a-059d-442f-83e8-8fb908cbc67b" />


<img width="959" height="790" alt="image" src="https://github.com/user-attachments/assets/7b903c35-bb9d-4440-be25-bd39d68b795b" />


<img width="256" height="48" alt="image" src="https://github.com/user-attachments/assets/1a314b11-eff4-4fa3-8681-a64c02f08e66" />


