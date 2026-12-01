import os
import torch
import torch.nn as nn
import json
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import shutil
from tqdm import tqdm
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Dict, Any
import sys
import warnings
warnings.filterwarnings("ignore")
from utils import embedding_space_visual, tokenizer, plot_radar_chart, calculate_patch_grid_size, plot_accuracy_tiers
from pretrained_model import lwm
import train_heads_config as thc
import time
import argparse
import torch
import peft
from peft import get_peft_model, LoraConfig, TaskType

# =========================================================================
# 1. ARGUMENT PARSING (Enabled & Modified)
# =========================================================================
parser = argparse.ArgumentParser(description="Train evaluation heads on pretrained model.")
# parser.add_argument('--weights', type=str, required=True, 
#                     help='Path to the pretrained model weights (.pth file)')
parser.add_argument('--training_budget', type=float, default=1.0, 
                    help='Fraction of training data to use (e.g., 0.01 for 1%, 1.0 for 100%)')
args = parser.parse_args()

print(f"Running with Training Budget: {args.training_budget * 100}%")

# Set environment variable for CuBLAS deterministic behavior
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Ensure deterministic behavior
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

# =========================================================================
# LORA COMPATIBLE ATTENTION REPLACEMENT
# =========================================================================

class LoRACompatibleAttention(nn.Module):
    """
    A LoRA-friendly MultiheadAttention replacement that splits 
    in_proj_weight into separate q_proj, k_proj, v_proj layers.
    """
    def __init__(self, embed_dim, num_heads, dropout=0.0, batch_first=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        # Separate Linear layers for Q, K, V (LoRA can target these!)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # --- CRITICAL FIX: Dummy attributes to satisfy nn.TransformerEncoderLayer introspection ---
        # PyTorch checks these to determine if it can use the fast C++ path. 
        # Setting them to None forces the use of our custom forward method.
        self.in_proj_bias = None
        self.in_proj_weight = None
        self.bias_k = None
        self.bias_v = None
        self.add_zero_attn = False
        # ------------------------------------------------------------------------------------------

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None, need_weights=True, is_causal=False):
        # 1. Handle Batch First logic manually
        if self.batch_first:
            batch_size, seq_len, _ = query.shape
        else:
            seq_len, batch_size, _ = query.shape
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        
        # 2. Project Q, K, V separately
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # 3. Reshape for Multi-head Attention
        # (B, Seq, Heads, Dim) -> (B, Heads, Seq, Dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 4. Scaled Dot-Product Attention
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout.p if self.training else 0.0, is_causal=is_causal
        )

        # 5. Reshape back and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        
        if not self.batch_first:
            attn_output = attn_output.transpose(0, 1)
            
        output = self.out_proj(attn_output)
        
        # Return tuple to match nn.MultiheadAttention signature
        return output, None

def convert_model_to_lora_friendly(model):
    """
    Iterates through the model and replaces standard nn.MultiheadAttention 
    with LoRACompatibleAttention, copying the weights.
    """
    print(">>> Performing Model Surgery: Splitting fused Attention layers...")
    
    def split_weights(fused_weight, fused_bias, embed_dim):
        w_q, w_k, w_v = fused_weight.chunk(3, dim=0)
        if fused_bias is not None:
            b_q, b_k, b_v = fused_bias.chunk(3, dim=0)
        else:
            b_q = b_k = b_v = None
        return (w_q, b_q), (w_k, b_k), (w_v, b_v)

    for name, module in model.named_modules():
        if isinstance(module, nn.TransformerEncoderLayer):
            old_attn = module.self_attn
            embed_dim = old_attn.embed_dim
            num_heads = old_attn.num_heads
            dropout = old_attn.dropout
            batch_first = getattr(old_attn, 'batch_first', True) # Grab batch_first
            
            # Create replacement
            new_attn = LoRACompatibleAttention(embed_dim, num_heads, dropout, batch_first)
            
            # COPY WEIGHTS
            (wq, bq), (wk, bk), (wv, bv) = split_weights(old_attn.in_proj_weight, old_attn.in_proj_bias, embed_dim)
            
            new_attn.q_proj.weight.data = wq
            if bq is not None: new_attn.q_proj.bias.data = bq
            new_attn.k_proj.weight.data = wk
            if bk is not None: new_attn.k_proj.bias.data = bk
            new_attn.v_proj.weight.data = wv
            if bv is not None: new_attn.v_proj.bias.data = bv
            
            new_attn.out_proj.weight.data = old_attn.out_proj.weight.data
            if old_attn.out_proj.bias is not None:
                new_attn.out_proj.bias.data = old_attn.out_proj.bias.data
            
            module.self_attn = new_attn
            
    print(">>> Model Surgery Complete. Q/K/V are now separate Linear layers.")
    return model
# Worker initialization for DataLoader to ensure reproducible shuffling
def worker_init_fn(worker_id):
    np.random.seed(42 + worker_id)

# List of TaskHeads
task_heads = [
    thc.LosNlosClassificationHead,
    thc.BeamPredictionHead,
    thc.ChannelInterpolationHead,
    thc.ChannelEstimationHead,
    thc.ChannelChartingHead
]

# Fine-tuning wrapper for LWM and downstream model
class FineTuningWrapper(nn.Module):
    def __init__(self, model, task_head, fine_tune_layers="full"):
        """
        Initialize the FineTuningWrapper to manage fine-tuning of a model with a task-specific head.

        Args:
            model (nn.Module): The base model (e.g., LWM) to be fine-tuned.
            task_head (nn.Module): The task-specific head for downstream tasks.
            fine_tune_layers (str or list, optional): Specifies which layers to fine-tune.
                If "full", all model layers are unfrozen. If a list, only specified layers are unfrozen.
                Defaults to "full".

        Raises:
            ValueError: If a specified layer in fine_tune_layers is not found in the model.
        """
        super().__init__()
        self.model = model
        self.task_head = task_head

        # Check if the model is a LoRA/PEFT model
        is_peft = isinstance(self.model, peft.PeftModel)

        if is_peft:
            # If LoRA is active, PEFT already handled freezing the base model 
            # and unfreezing the adapters. We do nothing to self.model here.
            pass 
        else:
            # --- ORIGINAL LOGIC for standard Fine-Tuning ---
            # Freeze all layers initially
            for param in self.model.parameters():
                param.requires_grad = False
            
            # Handle fine-tuning layers
            if fine_tune_layers is not None:
                if fine_tune_layers == "full":
                    for param in self.model.parameters():
                        param.requires_grad = True
                else:
                    available_layers = [name for name, _ in self.model.named_parameters()]
                    for layer in fine_tune_layers:
                        if not any(layer in lname for lname in available_layers):
                            raise ValueError(f"Layer '{layer}' not found.")
                    for name, param in self.model.named_parameters():
                        if any(layer in name for layer in fine_tune_layers):
                            param.requires_grad = True
        
        # # Freeze all layers initially
        # for param in self.model.parameters():
        #     param.requires_grad = False
        
        # # Handle fine-tuning layers
        # if fine_tune_layers is not None:
        #     if fine_tune_layers == "full":
        #         # Unfreeze all layers if "full" is specified
        #         for param in self.model.parameters():
        #             param.requires_grad = True
        #     else:
        #         # Get a list of all available layer names in the model
        #         available_layers = [name for name, _ in self.model.named_parameters()]
                
        #         # Validate that specified layers exist in the model
        #         for layer in fine_tune_layers:
        #             if not any(layer in lname for lname in available_layers):
        #                 raise ValueError(
        #                     f"Layer '{layer}' not found in the model. "
        #                     f"Available layers: {available_layers}"
        #                 )
                
        #         # Unfreeze only the specified layers
        #         for name, param in self.model.named_parameters():
        #             if any(layer in name for layer in fine_tune_layers):
        #                 param.requires_grad = True

    # Add grid_dim: Tuple[int, int] to the signature
    def forward(self, x, grid_dim: Tuple[int, int], input_type="cls_emb", selected_tokens=None):
        """
        Forward pass through the model and task head...
        Args:
            x (torch.Tensor): Input tensor to the model.
            grid_dim (Tuple[int, int]): The (N_ant_patches, N_sub_patches) grid dimensions for this batch. # <<< ADDED DOCSTRING
            input_type (str, optional): Type of embedding...
            ...
        """
        # Extract grid dimensions
        N_ant_batch, N_sub_batch = grid_dim # <<< ADD THIS LINE

        if input_type == "raw":
            task_input = x
        else:
            # --- Pass grid dims to the base model ---
            embeddings = self.model(
                x,
                N_ant_batch=N_ant_batch,    
                N_sub_batch=N_sub_batch     
            )
            # --- END Pass ---

            # --- Process embeddings (logic remains the same) ---
            if input_type == "cls_emb":
                task_input = embeddings[:, [0]] # Keep dim for consistency
            elif input_type == "channel_emb":
                 # Assuming fine-tuning doesn't add a CLS token if not present in input
                 # Or adjust if your base model's forward_features adds one
                task_input = embeddings
            elif input_type == "combined":
                task_input = embeddings
            elif input_type == "mean_pooled":
                task_input = torch.mean(embeddings, dim=1, keepdim=True) # Use keepdim=True
            elif input_type == "arbitrary_concat":
                # Ensure selected_tokens is valid before indexing
                if selected_tokens is None or not isinstance(selected_tokens, (list, torch.Tensor)):
                     raise ValueError("selected_tokens must be a list or tensor for arbitrary_concat")
                task_input = embeddings[:, selected_tokens]
            elif input_type == "arbitrary_meanPooled":
                 if selected_tokens is None or not isinstance(selected_tokens, (list, torch.Tensor)):
                     raise ValueError("selected_tokens must be a list or tensor for arbitrary_meanPooled")
                 # Ensure selected_tokens are valid indices
                 # Add check if needed: max_idx = embeddings.shape[1] - 1 ...
                 task_input = torch.mean(embeddings[:, selected_tokens], dim=1, keepdim=True) # Use keepdim=True
            else:
                raise ValueError(f"Unsupported input_type in FineTuningWrapper: {input_type}")

        return self.task_head(task_input)

def nmse(y_true, y_pred):
    """
    Calculate the Normalized Mean Squared Error (NMSE) between true and predicted values.

    Args:
        y_true (array-like): Ground truth values.
        y_pred (array-like): Predicted values.

    Returns:
        float: The NMSE value, computed as the mean squared error divided by the mean
               squared magnitude of the true values.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred)**2) / np.mean(np.abs(y_true)**2)

def pow2db(nmse):
    """
    Convert a Normalized Mean Squared Error (NMSE) value to decibels (dB).

    Args:
        nmse (float): The NMSE value to convert.

    Returns:
        float: The NMSE value in decibels, calculated as 10 * log10(nmse).
    """
    return 10 * np.log10(nmse)

def finetune(
    base_model: nn.Module,
    train_loader: DataLoader,
    head_type: str = '1d',
    grid_dim: Optional[tuple] = None,
    val_loader: Optional[DataLoader] = None,
    test_loader: Optional[DataLoader] = None,
    input_type: str = "cls_emb",
    fine_tune_layers: Optional[str] = None,
    optimizer_config: Optional[Dict[str, Any]] = None,
    scheduler_config: Optional[Dict[str, Any]] = None,
    epochs: int = 50,
    device: str = "cuda",
    task: Optional[str] = None,
    d_model: Optional[int] = None,
    sequence_length: Optional[int] = None,
    selected_tokens: Optional[List[int]] = None,
    bbox_coord: Optional[float] = None,
    max_head_pars: int = 1e5,
    max_wrapper_pars: int = 3e6,
    # --- LORA ARGS ---
    use_lora: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    lora_target_modules: Optional[List[str]] = None,
    lora_modules_to_save: Optional[List[str]] = None
    # ---------------------
) -> Tuple[nn.Module, List[float], List[float], List[float], List[float], List[torch.Tensor], List[torch.Tensor]]:
    """
    Fine-tune a pre-trained base model with a task-specific head on a given dataset.

    Args:
        base_model (nn.Module): Pre-trained base model (e.g., LWM) to fine-tune.
        train_loader (DataLoader): DataLoader for the training dataset.
        val_loader (Optional[DataLoader]): DataLoader for the validation dataset. Defaults to None.
        test_loader (Optional[DataLoader]): DataLoader for the test dataset. Defaults to None.
        input_type (str): Type of input embedding to use. Options: 'cls_emb', 'mean_pooled',
            'channel_emb', 'combined', 'arbitrary_meanPooled'. Defaults to 'cls_emb'.
        fine_tune_layers (Optional[str]): Layers to fine-tune in the base model. If 'full', all
            layers are fine-tuned; if a list, only specified layers are fine-tuned. Defaults to None.
        optimizer_config (Optional[Dict[str, Any]]): Configuration for the optimizer.
            Defaults to {'lr': 1e-3} if None.
        scheduler_config (Optional[Dict[str, Any]]): Configuration for the learning rate scheduler.
            Defaults to {'step_size': 1000, 'gamma': 0.99} if None.
        epochs (int): Number of training epochs. Defaults to 50.
        device (str): Device for training ('cuda' or 'cpu'). Defaults to 'cuda'.
        task (Optional[str]): Task name. Options: 'LosNlosClassification', 'BeamPrediction',
            'ChannelInterpolation', 'ChannelEstimation', 'ChannelCharting'. Defaults to None.
        d_model (Optional[int]): Dimensionality of the model embeddings. Required.
        sequence_length (Optional[int]): Length of the input sequence. Required for
            'channel_emb' or 'combined' input types.
        selected_tokens (Optional[List[int]]): List of token indices for 'arbitrary_meanPooled'
            or 'arbitrary_concat' input types. Defaults to None.
        bbox_coord (Optional[float]): Bounding box coordinate (not used in the function).
            Defaults to None.
        max_head_pars (int): Maximum allowed parameters in the task head. Defaults to 100,000.
        max_wrapper_pars (int): Maximum allowed parameters in the wrapper. Defaults to 3,000,000.

    Returns:
        Tuple containing:
            - nn.Module: Fine-tuned wrapper model.
            - List[float]: Training losses per epoch.
            - List[float]: Validation losses per epoch.
            - List[float]: Test loss (single value) after training.
            - List[float]: Task-specific score (e.g., F1-score or normalized score).
            - List[torch.Tensor]: Ground truth labels from the test set.
            - List[torch.Tensor]: Predictions from the test set.

    Raises:
        ValueError: If task, d_model, or input_type is invalid, or required parameters
            (e.g., sequence_length, selected_tokens) are missing.
    """
    # Validate inputs
    if task is None or d_model is None:
        raise ValueError("Task and d_model must be provided.")
    if input_type not in ["cls_emb", "mean_pooled", "channel_emb", "combined", "arbitrary_meanPooled"]:
        raise ValueError(f"Invalid input_type: {input_type}")

    # Determine number of patches based on input type
    if input_type in ["cls_emb", "mean_pooled", "arbitrary_meanPooled"]:
        n_patches = 1
    elif input_type == "channel_emb":
        if sequence_length is None:
            raise ValueError("sequence_length must be provided for input_type 'channel_emb'.")
        n_patches = sequence_length
    elif input_type == "combined":
        if sequence_length is None:
            raise ValueError("sequence_length must be provided for input_type 'combined'.")
        n_patches = sequence_length
    else:  # arbitrary_meanPooled
        if selected_tokens is None:
            raise ValueError("selected_tokens must be provided for input_type 'arbitrary_meanPooled'.")
        n_patches = len(selected_tokens)

    # Define input dimension
    input_dim = (n_patches, d_model)

    # Dynamically determine output_dim for regression tasks
    output_dim = None
    if task in ["ChannelInterpolation", "ChannelEstimation"]:
        for batch in train_loader:
            output_dim = batch[1].shape[1:]
            break  # Use the first batch to determine output shape

    # Handle DataParallel models
    if isinstance(base_model, nn.DataParallel):
        base_model = base_model.module

    # --- LORA ---
    if use_lora:
        print(f"Applying LoRA (r={lora_r}, alpha={lora_alpha})...")
        
        # Heuristic for PyTorch TransformerEncoderLayer:
        # Standard MHA fuses QKV, making them hard to target. 
        # Targeting the FFN layers (linear1, linear2) is standard and effective.
        if lora_target_modules is None:
            lora_target_modules = ["linear1", "linear2"] 
            
        peft_config = LoraConfig(
            r=lora_r, 
            lora_alpha=lora_alpha, 
            lora_dropout=lora_dropout,
            bias="none",
            # bias="lora_only",
            target_modules=lora_target_modules,
            # modules_to_save=["embedding", "enc_norm", "classifier"],
            # use_rslora=True,
            #use_dora=True,
            modules_to_save=lora_modules_to_save
        )
        
        base_model = get_peft_model(base_model, peft_config)
        base_model.print_trainable_parameters()
        
    # Initialize task-specific head
    if task == "LosNlosClassification":
        if head_type == '2d':
            if grid_dim is None: raise ValueError("grid_dim is required for 2D head.")
            task_head = thc.LosNlosClassificationHead(input_dim, grid_dim)
        else:  # '1d'
            task_head = thc.LosNlosClassificationHead(input_dim)
    
    elif task == "BeamPrediction":
        if head_type == '2d':
            if grid_dim is None: raise ValueError("grid_dim is required for 2D head.")
            task_head = thc.BeamPredictionHead(input_dim, grid_dim)
        else: # '1d'
            task_head = thc.BeamPredictionHead(input_dim)

    elif task == "ChannelInterpolation":
        if head_type == '2d':
            if grid_dim is None: raise ValueError("grid_dim is required for 2D head.")
            task_head = thc.ChannelInterpolationHead(input_dim, grid_dim, output_dim)
        else: # '1d'
            task_head = thc.ChannelInterpolationHead(input_dim, output_dim)

    elif task == "ChannelEstimation":
        if head_type == '2d':
            if grid_dim is None: raise ValueError("grid_dim is required for 2D head.")
            task_head = thc.ChannelEstimationHead(input_dim, grid_dim, output_dim)
        else: # '1d'
            task_head = thc.ChannelEstimationHead(input_dim, output_dim)
    elif task == "ChannelCharting":
        if head_type == '2d':
            if grid_dim is None: raise ValueError("grid_dim is required for 2D head.")
            task_head = thc.ChannelChartingHead(input_dim, grid_dim)
        else: # '1d'
            task_head = thc.ChannelChartingHead(input_dim)
            
    else:
        raise ValueError(f"Unsupported task: {task}")

    # Set up loss criterion
    if task in ["LosNlosClassification", "BeamPrediction"]:
        criterion = nn.CrossEntropyLoss()
    elif task in ["ChannelInterpolation", "ChannelEstimation", "ChannelCharting"]:
        criterion = nn.MSELoss()

    # Initialize the fine-tuning wrapper
    fine_tune_layers_config = None if task == "None" else fine_tune_layers
    wrapper = FineTuningWrapper(
        model=base_model,
        task_head=task_head,
        fine_tune_layers=fine_tune_layers_config
    )
    wrapper = wrapper.to(device)

    # --- MOVE AUDIT PRINTS HERE ---
    trainable_names = [n for n, p in wrapper.named_parameters() if p.requires_grad]
    print(f"\n>>> Total Trainable Params: {sum(p.numel() for p in wrapper.parameters() if p.requires_grad)}")
    print(f">>> Sample Trainable Layers: {trainable_names[:5]}")

    #for name in trainable_names:
    #    if "lora_" not in name and "task_head" not in name and "enc_norm" not in name:
    #        print(f"!!! WARNING: Non-LoRA layer is trainable: {name}")
    # ------------------------------
    
    n_head_pars = count_parameters(wrapper.task_head)
    n_wrapper_pars = count_parameters(wrapper)
    print(f"\nNumber of head parameters:    {n_head_pars}")
    print(f"Number of wrapper parameters: {n_wrapper_pars}\n")
    if n_head_pars > max_head_pars or n_wrapper_pars > max_wrapper_pars:
        reasons = []
        if n_head_pars > max_head_pars:
            reasons.append(
                f"head parameters ({n_head_pars}) exceed maximum allowed ({max_head_pars})"
            )
        if n_wrapper_pars > max_wrapper_pars:
            reasons.append(
                f"wrapper parameters ({n_wrapper_pars}) exceed maximum allowed ({max_wrapper_pars})"
            )
        print("Stopping run because " + " and ".join(reasons))
        sys.exit(1)
        
    # Save universal LWM weights
    os.makedirs("submission", exist_ok=True)
    torch.save(base_model.state_dict(), "submission/model_checkpoint.pth")
    shutil.copy("pretrained_model.py", "submission/pretrained_model.py")
    shutil.copy("utils.py", "submission/utils.py")
    shutil.copy("train_heads_config.py", "submission/train_heads_config.py")
    shutil.copy("train_heads.py", "submission/train_heads.py")
    
    # Set default optimizer config if not provided
    if optimizer_config is None:
        optimizer_config = {"lr": 1e-3}
    # ==================================
    # 1. Separate parameters into Head (needs high LR) and Body/LoRA (needs low LR)
    head_params = []
    body_params = []
    
    for name, param in wrapper.named_parameters():
        if param.requires_grad:
            # Check if parameter belongs to the new Task Head
            if "task_head" in name:
                head_params.append(param)
            else:
                # This catches LoRA adapters, biases, and any unfreezed norms
                body_params.append(param)

    if use_lora:
        
        head_wd = optimizer_config.get("weight_decay", 0)
        print(head_wd)
        # LoRA/Body gets standard regularization (0.01) - prevents overfitting
        # This is standard practice for LoRA (see HuggingFace PEFT defaults)
        lora_wd = 1e-5
    
        print(f"Optimizer setup:")
        print(f"  > Head: LR {optimizer_config['lr']}, WD {head_wd}")
        print(f"  > Body: LR 1e-3, WD {lora_wd}")
    
        # 3. Define Optimizer with distinct groups
        optimizer = torch.optim.Adam([
            {
                'params': head_params, 
                'lr': optimizer_config['lr'], 
                'weight_decay': head_wd      
            }, 
            {
                'params': body_params, 
                'lr': 1e-3,                  
                'weight_decay': lora_wd      
            } 
        ])
    else:
        print(f"Optimizer (FFT): Global One-Liner. LR {optimizer_config['lr']}")
        optimizer = torch.optim.Adam(wrapper.parameters(), **optimizer_config)
    # ==================================
    if scheduler_config and scheduler_config.get("type") == "one_cycle":
        # Use OneCycleLR if specified in the config
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=optimizer_config.get("lr", 1e-2), # The peak learning rate
            total_steps=len(train_loader) * epochs, # Total number of training steps
            pct_start=0.2, # Percentage of steps for the warm-up phase
            div_factor=10, # Factor to determine the initial learning rate (max_lr / div_factor)
            final_div_factor=1e2 # Factor to determine the minimum LR (max_lr / final_div_factor)
        )
    else:
        # Fall back to your original StepLR if not specified
        if scheduler_config is None:
            scheduler_config = {"step_size": 1000, "gamma": 0.99}
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_config["step_size"],
            gamma=scheduler_config["gamma"]
        )
    # Initialize training utilities
    train_losses, val_losses, f1_scores = [], [], []
    predictions, ground_truth = [], []
    # --- START TIMER HERE ---
    print("\nStarting training loop...")
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(device=device)
    
    # Training loop
    for epoch in range(epochs):
        wrapper.train()
        epoch_loss = 0.0
        batch_count = 0
        train_preds, train_targets = [], []
        
        # Prepare a single validation batch
        val_batch = None
        val_iterator = iter(val_loader) if val_loader else None
        if val_iterator:
            try:
                val_batch = next(val_iterator)
            except StopIteration:
                val_iterator = None
                
        with tqdm(train_loader, desc=f"Task Epoch {epoch + 1}/{epochs}", leave=True) as progress_bar:
            for batch in progress_bar:
                input_data, targets = batch[0].to(device), batch[1].to(device)
                optimizer.zero_grad()
    
                outputs = wrapper(input_data, 
                                input_type=input_type,
                                grid_dim=grid_dim,
                                selected_tokens=selected_tokens)
                if task in ["LosNlosClassification", "BeamPrediction"]:
                    preds = torch.argmax(outputs, dim=1).cpu().numpy()
                    train_preds.extend(preds)
                    train_targets.extend(targets.cpu().numpy())
                elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                    train_preds.extend(outputs.cpu().detach().numpy().flatten())
                    train_targets.extend(targets.cpu().detach().numpy().flatten())
                loss = criterion(outputs, targets)
                
                loss.backward()

                torch.nn.utils.clip_grad_norm_(wrapper.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                batch_count += 1
                running_avg_loss = epoch_loss / batch_count
                
                train_metric = None
                if task in ["LosNlosClassification", "BeamPrediction"] and train_preds and train_targets:
                    train_metric = f1_score(train_targets, train_preds, average="weighted")
                elif task in ["ChannelInterpolation", "ChannelEstimation"] and train_preds and train_targets:
                    train_metric = nmse(train_targets, train_preds)
    
                val_loss = 0.0
                val_preds, val_targets = [], []
                if val_batch:
                    wrapper.eval()
                    with torch.no_grad():
                        val_input_data, val_targets_batch = val_batch[0].to(device), val_batch[1].to(device)
                        val_outputs = wrapper(val_input_data, grid_dim=grid_dim, input_type=input_type)
                        if task in ["LosNlosClassification", "BeamPrediction"]:
                            val_preds = torch.argmax(val_outputs, dim=1).cpu().numpy()
                            val_targets = val_targets_batch.cpu().numpy()
                        elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                            val_preds = val_outputs.cpu().numpy().flatten()
                            val_targets = val_targets_batch.cpu().numpy().flatten()
                        val_loss = criterion(val_outputs, val_targets_batch).item()
    
                    avg_val_loss = val_loss if val_loss > 0 else None
                    val_metric = None
                    if task in ["LosNlosClassification", "BeamPrediction"] and len(val_preds) and len(val_targets):
                        val_metric = f1_score(val_targets, val_preds, average="weighted")
                    elif task in ["ChannelInterpolation", "ChannelEstimation"] and len(val_preds) and len(val_targets):
                        val_metric = nmse(val_targets, val_preds)
    
                postfix_dict = {
                    "Batch Loss": f"{loss.item():.6f}",
                    "Avg Train Loss": f"{running_avg_loss:.6f}",
                }
                if train_metric is not None:
                    if task in ["LosNlosClassification", "BeamPrediction"]:
                        postfix_dict["Train F1-Score"] = f"{train_metric:.4f}"
                    elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                        postfix_dict["Train NMSE"] = f"{pow2db(train_metric):.6f}"
                if avg_val_loss is not None:
                    postfix_dict["Avg Val Loss"] = f"{avg_val_loss:.6f}"
                if val_metric is not None:
                    if task in ["LosNlosClassification", "BeamPrediction"]:
                        postfix_dict["Val F1-Score"] = f"{val_metric:.4f}"
                    elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                        postfix_dict["Val NMSE"] = f"{pow2db(val_metric):.6f}"
    
                progress_bar.set_postfix(postfix_dict)
                progress_bar.refresh()
    
            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)
    
            train_metric = None
            if task in ["LosNlosClassification", "BeamPrediction"] and train_preds and train_targets:
                train_metric = f1_score(train_targets, train_preds, average="weighted")
            elif task in ["ChannelInterpolation", "ChannelEstimation"] and train_preds and train_targets:
                train_metric = nmse(train_targets, train_preds)
    
            val_loss = 0.0
            val_preds, val_targets = [], []
            if val_loader:
                wrapper.eval()
                with torch.no_grad():
                    for batch in val_loader:
                        input_data, targets = batch[0].to(device), batch[1].to(device)
                        outputs = wrapper(input_data, grid_dim=grid_dim, input_type=input_type)
                        if task in ["LosNlosClassification", "BeamPrediction"]:
                            preds = torch.argmax(outputs, dim=1).cpu().numpy()
                            val_preds.extend(preds)
                            val_targets.extend(targets.cpu().numpy())
                        elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                            val_preds.extend(outputs.cpu().numpy().flatten())
                            val_targets.extend(targets.cpu().numpy().flatten())
                        elif task == "ChannelCharting":
                            val_preds.extend(outputs.cpu().numpy().flatten())
                            val_targets.extend(targets.cpu().numpy().flatten())
                        loss = criterion(outputs, targets)
                        val_loss += loss.item()
    
                avg_val_loss = val_loss / len(val_loader)
                val_losses.append(avg_val_loss)
    
                val_metric = None
                if task in ["LosNlosClassification", "BeamPrediction"] and val_preds and val_targets:
                    val_metric = f1_score(val_targets, val_preds, average="weighted")
                    f1_scores.append(val_metric)
                elif task in ["ChannelInterpolation", "ChannelEstimation"] and val_preds and val_targets:
                    val_metric = nmse(val_targets, val_preds)
                elif task == "ChannelCharting" and val_preds and val_targets:
                    val_metric = np.mean(np.abs(np.array(val_targets) - np.array(val_preds)))
    
                if val_metric is not None and task == "ChannelCharting":
                    print(f"Validation Prediction Error (meters) at epoch {epoch + 1}: {val_metric:.2f}")
    
            postfix_dict = {
                "Avg Train Loss": f"{avg_train_loss:.6f}",
            }
            if train_metric is not None:
                if task in ["LosNlosClassification", "BeamPrediction"]:
                    postfix_dict["Train F1-Score"] = f"{train_metric:.4f}"
                elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                    postfix_dict["Train NMSE"] = f"{pow2db(train_metric):.6f}"
            if avg_val_loss is not None:
                postfix_dict["Avg Val Loss"] = f"{avg_val_loss:.6f}"
            if val_metric is not None:
                if task in ["LosNlosClassification", "BeamPrediction"]:
                    postfix_dict["Val F1-Score"] = f"{val_metric:.4f}"
                elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                    postfix_dict["Val NMSE"] = f"{pow2db(val_metric):.6f}"
    
            progress_bar.set_postfix(postfix_dict)
            progress_bar.refresh()
    
            scheduler.step()
            
    # --- STOP TIMER HERE ---
    training_time = time.time() - start_time
    print(f"\n=============================================================")
    print(f"Training Time for {epochs} epochs: {training_time:.2f} seconds")
    if use_lora:
        print(f"Mode: LoRA (Trainable Params: {n_wrapper_pars})")
    else:
        print(f"Mode: FFT (Trainable Params: {n_wrapper_pars})")
    print(f"=============================================================\n")
    peak_vram_mb = torch.cuda.max_memory_allocated(device=device) / (1024 ** 2)
    print(f"Peak VRAM Usage: {peak_vram_mb:.2f} MB")

    # Test evaluation
    test_loss = 0.0
    test_preds, test_targets = [], []
    if test_loader:
        wrapper.eval()
        with torch.no_grad():
            for batch in test_loader:
                input_data, targets = batch[0].to(device), batch[1].to(device)
                outputs = wrapper(input_data, grid_dim=grid_dim, input_type=input_type)
                if epoch == epochs - 1:
                    predictions.append(outputs)
                    ground_truth.append(targets)
                if task in ["LosNlosClassification", "BeamPrediction"]:
                    preds = torch.argmax(outputs, dim=1).cpu().numpy()
                    test_preds.extend(preds)
                    test_targets.extend(targets.cpu().numpy())
                elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                    test_preds.extend(outputs.cpu().numpy().flatten())
                    test_targets.extend(targets.cpu().numpy().flatten())
                elif task == "ChannelCharting":
                    test_preds.extend(outputs.cpu().numpy().flatten())
                    test_targets.extend(targets.cpu().numpy().flatten())
                loss = criterion(outputs, targets)
                test_loss += loss.item()

        avg_test_loss = test_loss / len(test_loader)
        
        test_metric = None
        if task in ["LosNlosClassification", "BeamPrediction"] and test_preds and test_targets:
            test_metric = f1_score(test_targets, test_preds, average="weighted")
        elif task in ["ChannelInterpolation", "ChannelEstimation"] and test_preds and test_targets:
            test_metric = nmse(test_targets, test_preds)
        elif task == "ChannelCharting" and test_preds and test_targets:
            test_metric = np.mean(np.abs(np.array(test_targets) - np.array(test_preds)))
            
        print(f"Test Loss: {avg_test_loss:.6f}")
        if test_metric is not None:
            if task in ["LosNlosClassification", "BeamPrediction"]:
                print(f"Test F1-Score: {test_metric:.4f}")
            elif task in ["ChannelInterpolation", "ChannelEstimation"]:
                print(f"Test NMSE (dB): {pow2db(test_metric):.6f}")
            elif task == "ChannelCharting":
                print(f"Test Prediction Error (meters): {test_metric:.2f}")
                
    plt.figure(figsize=(10, 6), dpi=300)
    plt.plot(range(1, epochs + 1), train_losses, label="Train Loss")
    if val_losses:
        plt.plot(range(1, epochs + 1), val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Learning Curves")
    plt.legend()
    plt.grid(True)
    plt.show()

    test_losses = [avg_test_loss] if test_loader else []

    if task in ["LosNlosClassification", "BeamPrediction"]:
        score = test_metric
    elif task in ["ChannelInterpolation", "ChannelEstimation"]:
        db_value = pow2db(test_metric)
        db_min, db_max = -20.0, 0.0
        normalized = (db_value - db_min) / (db_max - db_min)
        score = 1.0 - normalized
        score = max(0.0, min(1.0, score))
    elif task == "ChannelCharting":
        localization_error = max(0.0, min(100.0, test_metric))
        score = (100.0 - localization_error) / 100.0
    
    print("\n=============================================================")
    print(f"The score for the {task} task is {score:.5f}")
    print("=============================================================\n")
    
    return wrapper, train_losses, val_losses, test_losses, score, ground_truth, predictions

def count_parameters(model):
    """
    Calculate the total number of learnable parameters in a PyTorch model.

    Args:
        model (nn.Module): The PyTorch model to count parameters for.

    Returns:
        int: The total number of parameters that require gradients.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GLOBAL_MAX_ANT_PATCHES = 32
GLOBAL_MAX_SUB_PATCHES = 16


        
# Process each task
scores = []
num_tasks = 5
for t in range(1, num_tasks + 1):
    # Set random seed for reproducibility
    seed = thc.training_configs[t-1]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups

    # # Load the file specified by the argument:
    # print(f"Loading weights from: {args.weights}")
    # checkpoint = torch.load(args.weights) 
    # # --- End Loading ---
    
    # Load universal LWM
    pretrained_checkpoint_path = "model_checkpoint.pth"
        
    universal_lwm = lwm(
        element_length=32, 
        d_model=64, 
        N_ant=GLOBAL_MAX_ANT_PATCHES,  
        N_sub=GLOBAL_MAX_SUB_PATCHES
    ).to(device)
    
    checkpoint = torch.load(pretrained_checkpoint_path, map_location=device)
    ## LoRA
    clean_state_dict = {k.replace("module.", ""): v for k, v in checkpoint.items()}    
    
    universal_lwm.load_state_dict(clean_state_dict, strict=True)
    # print(f"Pre-surgery Q mean:{universal_lwm.enc_layers[0].layer.self_attn.in_proj_weight[:64].mean()}")
    # print(f"DEBUG: Layer 0 in_proj_weight mean: {universal_lwm.enc_layers[0].layer.self_attn.in_proj_weight.mean().item():.6f}")
    
    # universal_lwm = convert_model_to_lora_friendly(universal_lwm)
    # print(f"Post-surgery Q mean:{universal_lwm.enc_layers[0].layer.self_attn.q_proj.weight.mean()}")
    # print(f"DEBUG: Layer 0 q_proj weight mean: {universal_lwm.enc_layers[0].layer.self_attn.q_proj.weight.mean().item():.6f}")
   
    # Create task directory
    task_dir = f"task_{t}"
    # task_dir = f"task_{t}_commit"
    os.makedirs(task_dir, exist_ok=True)
    
    # Load task configuration
    with open(f"{task_dir}/config.json", "r") as f:
        config = json.load(f)
    
    # Load data
    train_data = torch.load(f"{task_dir}/train_data.pt", map_location="cpu")
    val_data = torch.load(f"{task_dir}/val_data.pt", map_location="cpu") if os.path.exists(f"{task_dir}/val_data.pt") else None
    test_data = torch.load(f"{task_dir}/test_data.pt", map_location="cpu") if os.path.exists(f"{task_dir}/test_data.pt") else None
    
    # Retrieve training configuration and task head
    training_config = thc.training_configs[t-1]
    TaskHead = task_heads[t-1]
    
    # Display task name
    task_name = training_config['task']
    title = f" Task {t}: {task_name} "
    border = "+" + "-" * len(title) + "+"
    print()
    print(border)
    print(f"|{title}|")
    print(border)
    print()
    
    # Extract channels and labels
    train_channels = train_data["channels"]
    val_channels = val_data["channels"] if val_data else None
    test_channels = test_data["channels"] if test_data else None
    if t <= 2:
        train_labels = train_data["labels"].to(device).long()
        val_labels = val_data["labels"].to(device).long() if val_data else None
        test_labels = test_data["labels"].to(device).long() if test_data else None
    else:
        train_labels = train_data["labels"].to(device)
        val_labels = val_data["labels"].to(device) if val_data else None
        test_labels = test_data["labels"].to(device) if test_data else None

    # Apply Training Budget
    if args.training_budget < 1.0:
        total_samples = len(train_channels)
        subset_size = int(total_samples * args.training_budget)
        
        # Safety check: ensure at least 1 sample if budget > 0
        if subset_size == 0 and args.training_budget > 0:
            subset_size = 1
            
        print(f"Applying Training Budget {args.training_budget*100}%: Using {subset_size}/{total_samples} training samples.")
        
        # Use seed set at top of loop for deterministic sampling per budget
        indices = torch.randperm(total_samples)[:subset_size]
        
        train_channels = train_channels[indices]
        train_labels = train_labels[indices]
    
    # Move train_labels to device after slicing is done
    train_labels = train_labels.to(device)
    
    # =============================================================
    # 1. Get the shape from your loaded channel data
    task_n_ant = train_channels.shape[1]
    task_n_sub = train_channels.shape[2]
    
    # 2. Define the patch size (must match your tokenizer's patch_maker)
    # PATCH_ROWS = 1
    # PATCH_COLS = 16
    
    # 3. Call your helper function from utils.py
    patch_grid_h, patch_grid_w, _ = calculate_patch_grid_size(
        N_ant=task_n_ant, 
        N_sub=task_n_sub
    )
    
    # 4. This is the final grid_dim tuple you need
    grid_dim = (patch_grid_h, patch_grid_w)
    # =============================================================
    
    # Tokenize input data
    train_tokens = tokenizer(train_channels)
    val_tokens = tokenizer(val_channels) if val_channels is not None else None
    test_tokens = tokenizer(test_channels) if test_channels is not None else None
    
    # Determine sequence length
    sequence_length = train_tokens.shape[1]
    
    # Create datasets and data loaders
    train_dataset = TensorDataset(train_tokens, train_labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        worker_init_fn=worker_init_fn,
        num_workers=0  # Single-threaded for reproducibility
    )
    if val_data:
        val_dataset = TensorDataset(val_tokens, val_labels)
        val_loader = DataLoader(
            val_dataset,
            batch_size=training_config["batch_size"],
            shuffle=False,
            worker_init_fn=worker_init_fn,
            num_workers=0
        )
    else:
        val_loader = None
    if test_data:
        test_dataset = TensorDataset(test_tokens, test_labels)
        test_loader = DataLoader(
            test_dataset,
            batch_size=training_config["batch_size"],
            shuffle=False,
            worker_init_fn=worker_init_fn,
            num_workers=0
        )
    else:
        test_loader = None
    
    # Visualize embeddings before fine-tuning
    # embeddings = embedding_space_visual(
    #     universal_lwm,
    #     test_tokens,
    #     # --- PASS grid_dim ---
    #     grid_dim=grid_dim, # <<< ADD THIS LINE
    #     # --- END PASS ---
    #     input_type=training_config["input_type"],
    #     # batch_size removed, function processes full tensor now
    #     selected_tokens=training_config["selected_tokens"],
    #     task=training_config["task"],
    #     labels=test_labels if t <= 2 or t == 5 else None,
    #     visualization=True,
    #     visualization_method="tsne",
    #     device=device
    # )
    
    # Fine-tune the model
    wrapper, train_losses, val_losses, test_losses, score, ground_truth, predictions = finetune(
        base_model=universal_lwm,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        input_type=training_config["input_type"],
        fine_tune_layers=training_config["fine_tune_layers"],
        optimizer_config=training_config["optimizer_config"],
        scheduler_config=training_config["scheduler"],
        epochs=training_config["epochs"],
        task=training_config["task"],
        d_model=universal_lwm.d_model,
        sequence_length=sequence_length,
        selected_tokens=training_config["selected_tokens"],
        bbox_coord=config["bounding_box_coord"] if t == 5 else None,
        max_head_pars=config["max_head_parameters"],
        max_wrapper_pars=config["max_wrapper_parameters"],
        device=device,
        head_type='2d',
        grid_dim=grid_dim,
        # --- LORA CONFIGURATION ---
        # use_lora=True,
        use_lora=False,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.2,
        #lora_target_modules=["out_proj"],
        lora_target_modules=["q_proj", "out_proj"],
        #lora_target_modules=["k_proj", "q_proj", "v_proj", "out_proj", "linear1", "linear2"],
        # lora_target_modules=["linear1"linear1", "linear2"],
        #lora_target_modules=["v_proj", "linear1", "linear2"],
        # lora_target_modules=["linear1", "linear2", "in_proj_weight"],
        # lora_target_modules=["out_proj", "in_proj_weight"],
        # lora_target_modules=["linear1", "linear2"],
        #lora_modules_to_save=["classifier","enc_norm"]
        lora_modules_to_save=["enc_norm", "embedding"]
        #lora_modules_to_save = None
        #lora_modules_to_save=["enc_norm", "norm1", "norm2", "embedding"]
        # --------------------------
    )
    
    # [repro] t-SNE/plots disabled (cosmetic; do not affect score)
    finetuned_embeddings = None

    # Create submission directory
    task_dir = f"submission/task_{t}"
    os.makedirs(task_dir, exist_ok=True)
    
    # Save fine-tuned wrapper model weights
    wrapper_weights_path = os.path.join(task_dir, "wrapper.pt")
    torch.save(wrapper.state_dict(), wrapper_weights_path)
    print(f"Saved wrapper weights for task {t} to {wrapper_weights_path}")

    file_size_bytes = os.path.getsize(wrapper_weights_path)
    file_size_mb = file_size_bytes / (1024 * 1024)
    print(f"Actual Storage Footprint on disk: {file_size_mb:.2f} MB")

    # Save ground truth and predictions
    ground_truth_path = os.path.join(task_dir, "ground_truth.pt")
    predictions_path = os.path.join(task_dir, "predictions.pt")
    torch.save(ground_truth, ground_truth_path)
    torch.save(predictions, predictions_path)
    print(f"Saved ground truth and predictions for task {t}")
    
    # Save task score
    score_path = os.path.join(task_dir, "score.json")
    with open(score_path, "w") as f:
        json.dump(float(score), f, indent=7)
    print(f"Saved task score to {score_path}")
    
    scores.append(float(score))
    
# Calculate and save composite score
composite_score = np.mean(scores)
composite_score_path = os.path.join("submission", "composite_score.json")
with open(composite_score_path, "w") as f:
    json.dump(composite_score, f, indent=7)
print("Saved composite score")
    
# Create zip archive
shutil.make_archive("submission", format="zip", root_dir="submission")

# Define task names and baseline scores
task_names = ["LoS/NLoS\nClassification", "Beam\nPrediction", "Channel\nInterpolation", "Channel\nEstimation", "User\nLocalization"]
baseline_scores = [
    0.9396,
    0.6137,
    0.4165,
    0.4576,
    0.6711
]
# [repro] plot_radar_chart disabled
print('Per-task scores:', scores)
print('Composite:', float(np.mean(scores)))