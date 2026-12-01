from __future__ import annotations
import torch
import torch.nn as nn
from utils import patch_reconstructor
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Use GroupNorm instead of BatchNorm for small batch sizes (20-32)
        # GroupNorm(1) is equivalent to LayerNorm, which is best for rich embeddings
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(1, out_channels) 
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(1, out_channels)

        # Shortcut: Use 1x1 conv if channel counts change, otherwise Identity
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                # No norm needed on shortcut usually, but can add if strictly following ResNet
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        # Pre-activation or Post-activation? 
        # Standard ResNet is Post-activation (Conv -> BN -> ReLU).
        
        out = self.conv1(x)
        out = self.gn1(out)
        out = F.relu(out)
        
        out = self.conv2(out)
        out = self.gn2(out)
        
        out += self.shortcut(x)
        return F.relu(out)

class LosNlosClassificationHead(nn.Module):
    """
    Task head for LoS/NLoS classification.

    Takes flattened patch embeddings as input and outputs class logits for binary classification.

    Args:
        input_dim (tuple): (n_patches, d_model) — number of patches and feature dimension.
    """
    def __init__(self, input_dim, grid_dim=None):
        super().__init__()
        n_patches, d_model = input_dim
        flattened_dim = n_patches * d_model 
        self.classifier = nn.Sequential(
            nn.Linear(flattened_dim, 8),  
            nn.BatchNorm1d(8),       
            nn.ReLU(),                 
            nn.Dropout(0.1),           
            nn.Linear(8, 2), 
        )

    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, -1)  
        x = self.classifier(x)  
        return x

# class BeamPredictionHead(nn.Module):
#     """
#     A ResNet-inspired 2D CNN head with an aggressive stem that mimics the
#     successful 1D head's architecture for beam prediction.
#     """
#     def __init__(self, input_dim: tuple, grid_dim: tuple):
#         super().__init__()
#         n_patches, d_model = input_dim
#         self.patch_grid_H, self.patch_grid_W = grid_dim
#         assert n_patches == self.patch_grid_H * self.patch_grid_W, "Patch count mismatch."

#         # --- MODIFIED: A true 2D analogue of the aggressive 1D stem ---
#         self.stem = nn.Sequential(
#             # First downsampling step with a strided convolution
#             nn.Conv2d(in_channels=d_model, out_channels=64, kernel_size=3, stride=2, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
#             # Second downsampling step with max pooling
#             nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
#         )

#         # Residual stages
#         self.stage1 = self._make_layer(64, 128, num_blocks=2)
#         self.stage2 = self._make_layer(128, 256, num_blocks=2, stride=2)

#         # Global pooling and final classifier
#         self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
#         self.classifier = nn.Linear(256, 64)

#     def _make_layer(self, in_ch, out_ch, num_blocks, stride=1):
#         layers = [ResidualBlock2D(in_ch, out_ch, stride)]
#         for _ in range(1, num_blocks):
#             layers.append(ResidualBlock2D(out_ch, out_ch))
#         return nn.Sequential(*layers)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         B, P, D = x.shape
#         H, W = self.patch_grid_H, self.patch_grid_W

#         x = x.view(B, H, W, D).permute(0, 3, 1, 2)
        
#         # Process through the aggressive backbone
#         x = self.stem(x)
#         x = self.stage1(x)
#         x = self.stage2(x)
        
#         x = self.global_pool(x).view(B, -1)
#         logits = self.classifier(x)
#         return logits

class BeamPredictionHead(nn.Module):
    def __init__(self, input_dim: tuple, grid_dim: tuple, num_beams=64, use_token_fusion=False):
        """
        A ResNet-inspired 2D CNN head for beam prediction.
        
        Args:
            input_dim (tuple): (n_patches, d_model)
            grid_dim (tuple): (H, W) dimensions of the patch grid
            num_beams (int): Number of beam classes (e.g., 64)
            use_token_fusion (bool): Whether to fuse CLS and patch embeddings
        """
        super().__init__()
        n_patches, d_model = input_dim
        self.patch_grid_H, self.patch_grid_W = grid_dim
        self.use_fusion = use_token_fusion

        # Verify dimensions match
        assert n_patches == self.patch_grid_H * self.patch_grid_W, \
            f"Grid {grid_dim} does not match patch count {n_patches}"

        if self.use_fusion:
            # Assuming TokenFusion is defined elsewhere as in your snippet
            self.fusion_layer = TokenFusion(d_model)

        # 1. Stem: Project rich embedding to initial feature width
        # (B, D, H, W) -> (B, 32, H, W)
        self.stem = nn.Sequential(
            nn.Conv2d(d_model, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, 32),
            nn.ReLU(inplace=True)
        )

        # 2. ResNet Stages (Increasing width, constant resolution)
        # Using your provided ResidualBlock2D
        self.stage1 = self._make_layer(32, 32, num_blocks=2)
        self.stage2 = self._make_layer(32, 64, num_blocks=2)
        self.stage3 = self._make_layer(64, 128, num_blocks=2)

        # 3. Global Pooling & Classifier
        # Collapses (B, 128, H, W) -> (B, 128, 1, 1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Final Classifier with Dropout for small data (1k samples)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),  # Prevents overfitting on 1k samples
            nn.Linear(128, num_beams)
        )

    def _make_layer(self, in_ch, out_ch, num_blocks):
        layers = []
        # First block handles channel change (if any)
        layers.append(ResidualBlock2D(in_ch, out_ch))
        
        # Subsequent blocks keep channels constant
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock2D(out_ch, out_ch))
            
        return nn.Sequential(*layers)

    def forward(self, x):
        # x input: (B, P, D) or (B, P+1, D)
        
        # 1. Token Fusion Handling
        if self.use_fusion:
            x_main = x[:, 1:]                        # (B, P, D)
            x_skip = x[:, [0]].repeat(1, x_main.shape[1], 1)
            x = self.fusion_layer(x_main, x_skip)    # (B, P, D)
        
        B, P, D = x.shape
        H, W = self.patch_grid_H, self.patch_grid_W

        # 2. Reshape to 2D Grid
        # (B, P, D) -> (B, H, W, D) -> (B, D, H, W)
        x_grid = x.view(B, H, W, D).permute(0, 3, 1, 2)

        # 3. CNN Backbone
        x = self.stem(x_grid)     # -> (B, 32, H, W)
        x = self.stage1(x)        # -> (B, 32, H, W)
        x = self.stage2(x)        # -> (B, 64, H, W)
        x = self.stage3(x)        # -> (B, 128, H, W)

        # 4. Classification
        x = self.global_pool(x)   # -> (B, 128, 1, 1)
        logits = self.classifier(x) # -> (B, num_beams)
        
        return logits


class ChannelInterpolationHead(nn.Module):
    def __init__(self, input_dim: tuple, grid_dim: tuple, output_dim: tuple):
        super().__init__()
        n_patches, d_model = input_dim
        self.patch_grid_H, self.patch_grid_W = grid_dim
        _, self.n_rows, self.n_cols = output_dim
        
        # Target output size per patch (Real + Imag components)
        output_patch_dim = 32 
        
        # --- Configuration: The Funnel ---
        # We start at 128, reduce to 64, then to 32.
        # This forces the model to distill information at each step.
        channel_stages = [128, 64, 32] 
        
        # 1. Stem: Project Rich Embedding -> Initial Width (128)
        self.stem = nn.Sequential(
            nn.Conv2d(d_model, channel_stages[0], kernel_size=1, bias=False),
            nn.GroupNorm(1, channel_stages[0]), # GroupNorm(1) = LayerNorm
            nn.ReLU(inplace=True)
        )

        # 2. Body: Progressive ResNet Blocks (128->64->32)
        layers = []
        current_dim = channel_stages[0] # Start at 128
        
        # We skip the first element in the loop since we are already there
        # Loop targets: 64, then 32
        for target_dim in channel_stages[1:]:
            layers.append(ResidualBlock2D(current_dim, target_dim))
            current_dim = target_dim
            
        # Optional: Add one more block at the final size (32->32) to refine
        # This acts as the 3rd block in your original num_blocks=3 logic
        layers.append(ResidualBlock2D(channel_stages[-1], channel_stages[-1]))

        self.resnet_body = nn.Sequential(*layers)

        # 3. Head: Final projection
        # Input is now 32, Output is output_patch_dim (32)
        self.output_head = nn.Conv2d(current_dim, output_patch_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, P, D = x.shape
        H, W = self.patch_grid_H, self.patch_grid_W

        # (B, P, D) -> (B, D, H, W)
        x_grid = x.view(B, H, W, D).permute(0, 3, 1, 2)

        # Forward pass
        feat = self.stem(x_grid)         # -> (B, 128, H, W)
        feat = self.resnet_body(feat)    # -> (B, 32, H, W)
        output_patches_grid = self.output_head(feat)
        
        # (B, Out, H, W) -> (B, P, Out)
        patches_for_recon = output_patches_grid.permute(0, 2, 3, 1).reshape(B, P, -1)
        
        # Reconstruct
        return patch_reconstructor(patches_for_recon, self.n_rows, self.n_cols)

class ChannelEstimationHead(nn.Module):
    """
    A simple 2D-aware head using a 3-layer Conv2d stack with a residual connection.
    """
    def __init__(self, input_dim: tuple, grid_dim: tuple, output_dim: tuple):
        super().__init__()
        n_patches, d_model = input_dim
        self.patch_grid_H, self.patch_grid_W = grid_dim
        _, self.n_rows, self.n_cols = output_dim
        output_patch_dim = 32  # 4 * 4 * 2 for real/imag
        
        assert n_patches == self.patch_grid_H * self.patch_grid_W, "Patch count mismatch."

        # The main stack of three convolutional layers
        self.conv_stack = nn.Sequential(
            nn.Conv2d(d_model, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            # nn.BatchNorm2d(128),
            # nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
        )

        # A separate 1x1 convolution for the final output projection
        self.output_conv = nn.Conv2d(64, output_patch_dim, kernel_size=1)
        
        # A 1x1 convolution to match the channel dimension for the residual connection
        self.shortcut = nn.Conv2d(d_model, 64, kernel_size=1, bias=False)
        
        self.final_activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, P, D = x.shape
        H, W = self.patch_grid_H, self.patch_grid_W

        # 1. Reshape the sequence of patches back into a 2D grid
        x_grid = x.view(B, H, W, D).permute(0, 3, 1, 2)

        # 2. Process the grid through the main convolutional stack
        x_processed = self.conv_stack(x_grid)
        
        # 3. Add the residual connection
        # Project the original input and add it to the processed features
        x_final = self.final_activation(x_processed + self.shortcut(x_grid))

        # 4. Project to the final output patch dimension
        output_patches_grid = self.output_conv(x_final)
        
        # 5. Reshape for the patch_reconstructor function
        patches_for_recon = output_patches_grid.permute(0, 2, 3, 1).reshape(B, P, -1)
        
        # 6. Reconstruct the final channel matrix
        reconstructed_channel = patch_reconstructor(patches_for_recon, self.n_rows, self.n_cols)
        return reconstructed_channel
  
class ChannelChartingHead(nn.Module):
    def __init__(self, input_dim: tuple, grid_dim: tuple):
        super().__init__()
        n_patches, d_model = input_dim
        self.patch_grid_H, self.patch_grid_W = grid_dim
        
        assert n_patches == self.patch_grid_H * self.patch_grid_W, "Patch count mismatch."

        # --- Configuration: The Funnel (Identical to Interpolation) ---
        channel_stages = [128, 64, 32] 
        
        # 1. Stem: Project Rich Embedding -> 128
        self.stem = nn.Sequential(
            nn.Conv2d(d_model, channel_stages[0], kernel_size=1, bias=False),
            nn.GroupNorm(1, channel_stages[0]),
            nn.ReLU(inplace=True)
        )

        # 2. Body: Progressive ResNet Blocks (128->64->32)
        layers = []
        current_dim = channel_stages[0]
        
        for target_dim in channel_stages[1:]:
            # ResidualBlock2D handles the channel reduction automatically
            layers.append(ResidualBlock2D(current_dim, target_dim))
            current_dim = target_dim
            
        # Optional: Refine at final dimension (32->32)
        layers.append(ResidualBlock2D(channel_stages[-1], channel_stages[-1]))
        
        self.resnet_body = nn.Sequential(*layers)

        # 3. Head: Global Pool + MLP for Coordinates
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Input features: 32 (from the funnel end)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 16),      # Further compress 32 -> 16
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),        # Safety against overfitting 300 samples
            nn.Linear(16, 2)        # Final 2D coordinates
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, P, D = x.shape
        H, W = self.patch_grid_H, self.patch_grid_W

        # (B, P, D) -> (B, D, H, W)
        x_grid = x.view(B, H, W, D).permute(0, 3, 1, 2)

        # Backbone (Funnel)
        x = self.stem(x_grid)      # -> (B, 128, H, W)
        x = self.resnet_body(x)    # -> (B, 32, H, W)

        # Head
        x = self.global_pool(x)    # -> (B, 32, 1, 1)
        coords = self.regressor(x) # -> (B, 2)
        
        return coords

# training_configs is a list of dictionaries, each specifying the setup for one downstream task.
# Each entry includes:
# - task: Name of the task.
# - optimizer_config: Learning rate for the optimizer.
# - scheduler: Step size and decay rate for the learning rate scheduler.
# - epochs: Total number of training epochs.
# - batch_size: Number of samples per batch.
# - loss_function: Loss type ("CrossEntropyLoss" or "MSELoss").
# - seed: Random seed for reproducibility.
# - fine_tune_layers: Specifies which parts of the LWM model to fine-tune:
#     • "full" means all layers are trainable
#     • A list like ["layers.10", "layers.11"] specifies partial fine-tuning
# - input_type: Type of embedding input used from LWM:
#     • "cls_emb", "channel_emb", "mean_pooled", etc.
# - selected_tokens: Specific tokens to select for input, used in some tasks.

training_configs = [
    {  # Task 1
        "task": "LosNlosClassification",
        "optimizer_config": {"lr": 1e-3, "weight_decay": 1e-2},
        "scheduler": {"step_size": 180, "gamma": 0.2},
        "epochs": 250,
        "batch_size": 100,
        "seed": 42,
        "fine_tune_layers": "full",
        "input_type": "channel_emb",
        "selected_tokens": None
    },
    {  # Task 2
        "task": "BeamPrediction",
        "optimizer_config": {"lr": 1e-2, "weight_decay": 1e-5},
        "scheduler": {"step_size": 30, "gamma": 0.5},
        "epochs": 200,
        "batch_size": 200,
        "seed": 42,
        "fine_tune_layers": "full",
        "input_type": "channel_emb",
        "selected_tokens": None
    },
    {  # Task 3
        "task": "ChannelInterpolation",
        "optimizer_config": {"lr": 1e-2, "weight_decay": 1e-6},
        "scheduler": {"step_size": 70, "gamma": 0.2},
        "epochs": 100,
        "batch_size": 5,
        "seed": 42,
        "fine_tune_layers": "full",
        "input_type": "channel_emb",
        "selected_tokens": None
    },
    
    {  # Task 4
        "task": "ChannelEstimation",
        "optimizer_config": {"lr": 1e-2, "weight_decay": 1e-4},
        "scheduler": {"step_size": 100, "gamma": 0.2},
        "epochs": 110,
        "batch_size": 25,
        "seed": 42,
        "fine_tune_layers": "full",
        "input_type": "channel_emb",
        "selected_tokens": None
    },

    {  # Task 5
        "task": "ChannelCharting",
        "optimizer_config": {"lr": 1e-2, "weight_decay": 1e-6},
        "scheduler": {"step_size": 80, "gamma": 0.3},
        "epochs": 200,
        "batch_size": 25,
        "seed": 42,
        "fine_tune_layers": "full",
        "input_type": "channel_emb",
        "selected_tokens": None
    }
]
