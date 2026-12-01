import torch
import torch.nn as nn
import math
import torch.nn.functional as F  
# =========================================================================
# Re-usable Modules (Unchanged, all correct)
# =========================================================================

class LayerNormalization(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

    def forward(self, x):
        return self.layer(x)

# =========================================================================
# Positional Encoding Modules (Added .pos_embed property for clarity)
# =========================================================================

class LearnablePositionalEncoding(nn.Module):
    """Standard 1D learnable positional encoding."""
    def __init__(self, max_len, d_model):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pe, std=0.02)

    @property
    def pos_embed(self) -> torch.Tensor:
        """Helper property to get the PE tensor."""
        return self.pe

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class Learnable2DPositionalEncoding(nn.Module):
    """
    Factorized 2D Learnable Positional Encoding
    with dynamic interpolation.
    """
    def __init__(self, N_ant_max: int, N_sub_max: int, d_model: int):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even."
        d_half = d_model // 2
        
        # Store max grid size
        self.N_ant_max = N_ant_max
        self.N_sub_max = N_sub_max
        
        # Parameters for the *max* grid size
        self.ant_embed = nn.Parameter(torch.zeros(1, N_ant_max, 1, d_half))
        self.sub_embed = nn.Parameter(torch.zeros(1, 1, N_sub_max, d_half))
        nn.init.trunc_normal_(self.ant_embed, std=0.02)
        nn.init.trunc_normal_(self.sub_embed, std=0.02)

    def _get_pe_table(self, N_ant: int, N_sub: int, device: torch.device) -> torch.Tensor:
        """
        Generates the PE table for a given grid size (N_ant, N_sub)
        by interpolating the max-sized parameters.
        """
        # Interpolate antenna embedding: (1, N_ant_max, 1, d_half) -> (1, N_ant, 1, d_half)
        # Permute to (B, C, H, W) format for interpolate: (1, d_half, N_ant_max, 1)
        ant_embed_permuted = self.ant_embed.permute(0, 3, 1, 2)
        ant_embed_interp = F.interpolate(
            ant_embed_permuted, 
            size=(N_ant, 1), 
            mode='bilinear', 
            align_corners=False
        )
        # Permute back: (1, N_ant, 1, d_half)
        pe_ant = ant_embed_interp.permute(0, 2, 3, 1)
        pe_ant = pe_ant.expand(-1, -1, N_sub, -1) # (1, N_ant, N_sub, d_half)
        
        # Interpolate subcarrier embedding: (1, 1, N_sub_max, d_half) -> (1, 1, N_sub, d_half)
        # Permute: (1, d_half, 1, N_sub_max)
        sub_embed_permuted = self.sub_embed.permute(0, 3, 1, 2)
        sub_embed_interp = F.interpolate(
            sub_embed_permuted, 
            size=(1, N_sub), 
            mode='bilinear', 
            align_corners=False
        )
        # Permute back: (1, 1, N_sub, d_half)
        pe_sub = sub_embed_interp.permute(0, 2, 3, 1)
        pe_sub = pe_sub.expand(-1, N_ant, -1, -1) # (1, N_ant, N_sub, d_half)
        
        # Concatenate and flatten
        pe_2d = torch.cat((pe_ant, pe_sub), dim=-1) # (1, N_ant, N_sub, D)
        
        P = N_ant * N_sub
        return pe_2d.view(1, P, -1).to(device) # (1, P, D)

    def forward(self, x: torch.Tensor, N_ant_batch: int, N_sub_batch: int) -> torch.Tensor:
        """Adds interpolated PE to a full (non-masked) sequence."""
        B, P, D = x.shape
        if not (P == N_ant_batch * N_sub_batch):
             raise ValueError(f"Patch count mismatch: P={P} vs N_ant*N_sub={N_ant_batch * N_sub_batch}")

        pe_table = self._get_pe_table(N_ant_batch, N_sub_batch, x.device)
        return x + pe_table

# =========================================================================
# Corrected WiMAE Model
# =========================================================================

class WiMAE(nn.Module):
    def __init__(self,
                 N_ant: int,  # This is N_ant_MAX
                 N_sub: int,  # This is N_sub_MAX
                 element_length=32,
                 d_model=128,
                 encoder_layers=12,
                 decoder_layers=4,
                 n_heads_enc=8,
                 n_heads_dec=4,
                 dropout=0.1,
                 mask_ratio=0.75,
                 seed=42,
                 pos_encoding_type: str = '2d'):
        
        super().__init__()
        self.d_model = d_model
        self.mask_ratio = mask_ratio
        self.seed = seed
        self.rng = torch.Generator().manual_seed(seed)
        
        self.N_ant_max = N_ant # Store max size
        self.N_sub_max = N_sub # Store max size
        self.pos_encoding_type = pos_encoding_type

        # === Embedding ===
        self.embedding = nn.Linear(element_length, d_model)

        # === Positional Encoding ===
        if self.pos_encoding_type == "2d":
            self.enc_pos_embed = Learnable2DPositionalEncoding(N_ant, N_sub, d_model)
            self.dec_pos_embed = Learnable2DPositionalEncoding(N_ant, N_sub, d_model)
        elif self.pos_encoding_type == "1d":
            max_len = N_ant * N_sub
            self.enc_pos_embed = LearnablePositionalEncoding(max_len, d_model)
            self.dec_pos_embed = LearnablePositionalEncoding(max_len, d_model)
        else:
            raise ValueError(f"Unknown pos_encoding_type: {pos_encoding_type}")

        # === Encoder ===
        self.enc_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads_enc, dropout)
            for _ in range(encoder_layers)
        ])
        self.enc_norm = LayerNormalization(d_model)

        # === Decoder ===
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.dec_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads_dec, dropout)
            for _ in range(decoder_layers)
        ])
        self.dec_norm = LayerNormalization(d_model)
        self.pred_head = nn.Linear(d_model, element_length)

    def _get_rng(self, x: torch.Tensor) -> torch.Generator:
        """Helper to ensure the RNG is on the same device as the input."""
        # ✅ FIX: Check against x.device, not x.device.type
        if self.rng.device != x.device:
            self.rng = torch.Generator(device=x.device).manual_seed(self.seed)
        return self.rng

    def mask_patches(self, x):
        """Generates random permutations and returns the indices to keep."""
        B, P, _ = x.shape
        num_keep = int(P * (1 - self.mask_ratio))
        
        rng = self._get_rng(x)
        perms = torch.stack([
            torch.randperm(P, generator=rng, device=x.device) for _ in range(B)
        ], dim=0)
        
        ids_keep = perms[:, :num_keep]
        return ids_keep

    def forward_features(self, x, N_ant_batch, N_sub_batch):
        """Forward pass for downstream tasks (finetuning)."""
        x = self.embedding(x.float())
        # Pass grid dims to PE
        x = self.enc_pos_embed(x, N_ant_batch, N_sub_batch)
        for blk in self.enc_layers:
            x = blk(x)
        return self.enc_norm(x)

    def forward_reconstruction(self, x, N_ant_batch, N_sub_batch):
        """Forward pass for pre-training."""
        B, P_full, D_in = x.shape
        if not (P_full == N_ant_batch * N_sub_batch):
             raise ValueError(f"Grid size mismatch: P_full={P_full} vs N_ant*N_sub={N_ant_batch * N_sub_batch}")
        
        ids_keep = self.mask_patches(x)
        
        x_vis = x.gather(dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D_in))
        x_embedded = self.embedding(x_vis.float())
        
        # Get the *interpolated* full PE table for this batch's grid
        pos_embed_full = self.enc_pos_embed._get_pe_table(
            N_ant_batch, N_sub_batch, x.device
        ).expand(B, -1, -1) # (B, P_full, D)
        
        # Gather the PEs for only the visible patches
        pos_embed_vis = pos_embed_full.gather(
            dim=1, 
            index=ids_keep.unsqueeze(-1).expand(-1, -1, self.d_model)
        )
        x_encoded = x_embedded + pos_embed_vis
        for blk in self.enc_layers:
            x_encoded = blk(x_encoded)
        x_encoded = self.enc_norm(x_encoded)

        # --- DECODER PASS ---
        full_seq = self.mask_token.expand(B, P_full, self.d_model).clone()
        full_seq.scatter_(
            dim=1, 
            index=ids_keep.unsqueeze(-1).expand(-1, -1, self.d_model), 
            src=x_encoded
        )
        
        # Add interpolated decoder PE
        full_seq = self.dec_pos_embed(full_seq, N_ant_batch, N_sub_batch)
        
        for blk in self.dec_layers:
            full_seq = blk(full_seq)
        full_seq = self.dec_norm(full_seq)
        
        return self.pred_head(full_seq), ids_keep

    def forward(self, x, pretrain=False, N_ant_batch=None, N_sub_batch=None):
        # Handle 1D PE (which doesn't need grid dims)
        if self.pos_encoding_type == '1d':
            if pretrain:
                # Call old 1D-compatible reconstruction
                return super(WiMAE, self).forward_reconstruction(x)
            else:
                return super(WiMAE, self).forward_features(x)

        # 2D PE logic
        if N_ant_batch is None or N_sub_batch is None:
            raise ValueError("N_ant_batch and N_sub_batch must be provided for 2D PE.")
            
        if pretrain:
            # This will now return a (pred, ids_keep) tuple
            return self.forward_reconstruction(x, N_ant_batch, N_sub_batch) 
        else:
            return self.forward_features(x, N_ant_batch, N_sub_batch)

# Alias for compatibility
lwm = WiMAE