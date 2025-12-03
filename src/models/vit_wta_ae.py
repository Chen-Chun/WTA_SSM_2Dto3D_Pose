import torch
import torch.nn as nn
import torch.nn.functional as F

class ViTConfig:
    """
    根據論文參數設定:
    Input: (B, T, 17, 2)
    Joints: 17
    Frames: 71
    Embed Dim: 64 (論文圖 3-5)
    Depth: 4 (Encoder) + 4 (Decoder)
    Heads: 4
    FFN Dim: 128
    """
    def __init__(self):
        self.num_joints = 17
        self.in_chans = 2
        self.embed_dim = 64
        self.depth = 4
        self.num_heads = 4
        self.mlp_ratio = 2.0  # FFN dim 128 / Embed dim 64 = 2
        self.num_frames = 71
        self.dropout = 0.1

class PatchEmbed(nn.Module):
    """
    將關節座標 (x, y) 映射到特徵空間
    論文: Linear Embedding (B*T, 17, 2) -> (B*T, 17, 64)
    """
    def __init__(self, in_chans=2, embed_dim=64):
        super().__init__()
        self.proj = nn.Linear(in_chans, embed_dim)

    def forward(self, x):
        # x: (B*T, J, 2)
        x = self.proj(x)
        return x

class TransformerBlock(nn.Module):
    """
    標準 Transformer Encoder Block
    結構: LN -> MHSA -> Add -> LN -> FFN -> Add
    """
    def __init__(self, dim, num_heads, mlp_ratio=2., drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        
        # [修正] PyTorch 1.7.1 不支援 batch_first=True
        # 我們移除該參數，並在 forward 中手動轉置維度
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop)
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        # x shape: (Batch, Length, Dim)
        
        # 1. 先做 Norm
        x_norm = self.norm1(x)
        
        # [修正] 手動維度轉置: (Batch, Length, Dim) -> (Length, Batch, Dim)
        # 這樣才能餵給舊版 PyTorch 的 MultiheadAttention
        x_norm = x_norm.permute(1, 0, 2)
        
        # 2. Self-Attention
        # 注意：這裡輸入必須是 (Length, Batch, Dim)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        
        # [修正] 維度轉回來: (Length, Batch, Dim) -> (Batch, Length, Dim)
        attn_out = attn_out.permute(1, 0, 2)
        
        # 3. Residual Add
        x = x + attn_out
        
        # 4. FFN
        x = x + self.mlp(self.norm2(x))
        return x

class ViTAutoEncoder(nn.Module):
    """
    論文圖 3-5 架構: ViT AutoEncoder
    負責重建 2D 骨架，修復遮擋與偏差。
    """
    def __init__(self, config=ViTConfig()):
        super().__init__()
        self.config = config
        
        # 1. Linear Embedding & Joint Embedding
        self.patch_embed = PatchEmbed(config.in_chans, config.embed_dim)
        self.joint_embed = nn.Parameter(torch.zeros(1, config.num_joints, config.embed_dim))
        
        # 2. Encoder Stack x 4
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(config.embed_dim, config.num_heads, config.mlp_ratio, config.dropout)
            for _ in range(config.depth)
        ])
        
        # 3. Decoder Stack x 4
        # 論文中 Decoder 也是 Transformer 結構
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(config.embed_dim, config.num_heads, config.mlp_ratio, config.dropout)
            for _ in range(config.depth)
        ])
        
        # 4. Output Head
        self.head = nn.Linear(config.embed_dim, config.in_chans) # 64 -> 2 (dx, dy)

    def forward(self, x):
        # x shape: (B, T, J, 2) -> 需要 flatten 成 (B*T, J, 2) 進入 ViT
        B, T, J, C = x.shape
        x = x.view(B * T, J, C)
        
        # --- 前處理: Root-center & Scale (論文公式 3-6) ---
        # 這裡簡化為假設輸入已經做過基本正規化，或者在外部做
        root = x[:, 0:1, :] # 假設 index 0 是骨盆(root)
        x_centered = x - root
        
        # Embedding
        features = self.patch_embed(x_centered) # (B*T, J, 64)
        features = features + self.joint_embed # Add Joint Positional Embedding
        
        # Encoder
        latents = features
        for blk in self.encoder_blocks:
            latents = blk(latents)
            
        # Decoder
        # 在 Autoencoder 中，Decoder 直接拿 Latents 重建
        decoded = latents
        for blk in self.decoder_blocks:
            decoded = blk(decoded)
            
        # Output Head -> Residual (dx, dy)
        deltas = self.head(decoded) # (B*T, J, 2)
        
        # 加上 Residual 並還原 Root 位置
        x_recon = x_centered + deltas
        x_recon = x_recon + root
        
        # Reshape back to (B, T, J, 2)
        x_recon = x_recon.view(B, T, J, C)
        
        return x_recon

class WTASelector(nn.Module):
    """
    論文圖 3-6 與章節 3.2.3: WTA (Winner-Take-All) Selector
    
    邏輯:
    在推論(Inference)時，計算每一個 Frame 與其他 70 個 Frame 的 MSE 平均。
    選出 MSE 最小的那個 Frame 作為 "Best Frame" (最具代表性的關鍵幀)。
    """
    def __init__(self):
        super().__init__()

    def forward(self, x_recon):
        """
        x_recon: (B, T, J, C) - 重建後的 2D 骨架序列
        return: 
            best_frame: (B, 1, J, C) - 贏者全拿選出的最佳幀
            best_indices: (B,) - 最佳幀的索引
        """
        B, T, J, C = x_recon.shape
        
        # 計算 Frame 之間的 MSE 矩陣
        flat_x = x_recon.view(B, T, -1)
        
        # 方法 A: 嚴格按照論文 (O(T^2))
        # 由於 T=71 不大，這是可行的
        dists = torch.cdist(flat_x, flat_x, p=2) # (B, T, T) - L2 distance
        mse_scores = dists.pow(2).mean(dim=-1) # 對最後一個 T 平均
        
        # 找到誤差最小的 Index (Argmin)
        best_indices = torch.argmin(mse_scores, dim=1) # (B,)
        
        # 選出 Best Frame
        idx_expanded = best_indices.view(B, 1, 1, 1).expand(B, 1, J, C)
        best_frame = torch.gather(x_recon, 1, idx_expanded) # (B, 1, J, C)
        
        return best_frame, best_indices