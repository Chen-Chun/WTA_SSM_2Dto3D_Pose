import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MambaConfig:
    def __init__(self):
        self.d_model = 64      # 輸入特徵維度 (Joints * 2 or Hidden dim)
        self.d_state = 16      # SSM 狀態維度 (N in paper)
        self.d_conv = 4        # 局部卷積核大小
        self.expand = 2        # 擴展係數 (E in paper)
        self.num_layers = 2    # SSM 層數
        self.dt_rank = 4       # Delta 投影秩 (dim / 16)

class PytorchSelectiveScan(nn.Module):
    """
    使用純 PyTorch 實現 Mamba 的 Selective Scan (S6)。
    這是 Mamba 的核心：參數 A, B, C 隨輸入 x 動態變化。
    
    x: (B, L, D)
    dt: (B, L, D)
    A: (D, N)
    B: (B, L, N)
    C: (B, L, N)
    """
    @staticmethod
    def selective_scan(u, dt, A, B, C, D=None):
        batch_size, seq_len, d_inner = u.shape
        _, d_state = A.shape
        
        # 1. Discretization (離散化)
        # dt_A = exp(dt * A)  -> (B, L, D, N)
        # dt_B = dt * B       -> (B, L, D, N)
        
        # A is (D, N), dt is (B, L, D) -> broadcast
        dt_A = torch.exp(torch.einsum('bld,dn->bldn', dt, A))
        dt_B = torch.einsum('bld,bln->bldn', dt, B)
        
        # 2. Scan (Recurrence)
        # h_t = A_t * h_{t-1} + B_t * x_t
        # 這是序列操作，Python loop 會慢，但邏輯最清晰
        h = torch.zeros(batch_size, d_inner, d_state, device=u.device)
        ys = []
        
        for i in range(seq_len):
            # 獲取當前時間步的參數
            # u[:, i, :] is (B, D)
            # dt_A[:, i, :, :] is (B, D, N)
            # dt_B[:, i, :, :] is (B, D, N)
            
            u_i = u[:, i, :] # (B, D)
            
            # Update state
            # h = dt_A * h + dt_B * u
            # (B, D, N) = (B, D, N) * (B, D, N) + (B, D, N) * (B, D, 1)
            h = dt_A[:, i] * h + dt_B[:, i] * u_i.unsqueeze(-1)
            
            # Output
            # y = C * h
            # (B, D) = sum((B, D, N) * (B, 1, N), dim=-1)
            y_i = torch.einsum('bdn,bn->bd', h, C[:, i])
            ys.append(y_i)
            
        y = torch.stack(ys, dim=1) # (B, L, D)
        
        if D is not None:
            y = y + u * D
            
        return y

class MambaBlock(nn.Module):
    """
    單層 Mamba Block，包含:
    Linear -> Conv1d -> SiLU -> SSM (S6) -> Linear
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.d_inner = config.expand * config.d_model
        self.dt_rank = config.dt_rank
        
        # 1. Input Projection
        self.in_proj = nn.Linear(config.d_model, self.d_inner * 2, bias=False)

        # 2. 1D Convolution (Temporal mixing)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=config.d_conv,
            groups=self.d_inner,
            padding=config.d_conv - 1,
        )
        self.activation = nn.SiLU()

        # 3. SSM Parameters
        # Projection for dt, B, C (Selective Mechanism)
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + config.d_state * 2, bias=False
        )
        
        # Projection for dt
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # S4D parameters (A, D)
        # A initialized specifically (simplified here)
        A = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A)) # Learn log(A) to ensure positivity
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 4. Output Projection
        self.out_proj = nn.Linear(self.d_inner, config.d_model, bias=False)

    def forward(self, x):
        # x: (B, L, D)
        batch, seq_len, d_model = x.shape
        
        # 1. Input proj -> (B, L, 2*d_inner) -> split to (x, z)
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        
        # 2. Conv1d (requires B, C, L)
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :seq_len]
        x = x.transpose(1, 2)
        x = self.activation(x)
        
        # 3. SSM Selection
        # Compute dt, B, C based on x (Data Dependent)
        x_dbl = self.x_proj(x) # (B, L, dt_rank + 2*d_state)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        
        dt = self.dt_proj(dt) # (B, L, d_inner)
        dt = F.softplus(dt)   # Ensure positive timescale
        
        A = -torch.exp(self.A_log) # (d_inner, d_state) -> Negative A for stability
        
        # Run Selective Scan
        y = PytorchSelectiveScan.selective_scan(x, dt, A, B, C, self.D)
        
        # 4. Gating (z) and Output
        y = y * F.silu(z)
        out = self.out_proj(y)
        
        return out

class SSMSmoother(nn.Module):
    """
    對應論文: 使用 SSM 提取連續 Frame 的平滑骨架。
    輸入: (B, T, J*2)
    輸出: (B, T, J*2) - 平滑後的骨架
    """
    def __init__(self, input_dim=34, hidden_dim=64, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        config = MambaConfig()
        config.d_model = hidden_dim
        config.num_layers = num_layers
        
        self.layers = nn.ModuleList([
            MambaBlock(config) for _ in range(num_layers)
        ])
        
        self.norm_f = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x: (B, T, J, 2) -> Flatten to (B, T, J*2)
        B, T, J, C = x.shape
        x_flat = x.view(B, T, J*C)
        
        # Projection
        x_emb = self.input_proj(x_flat)
        
        # SSM Layers
        for layer in self.layers:
            # Simple Residual connection
            x_emb = x_emb + layer(x_emb)
            
        x_emb = self.norm_f(x_emb)
        
        # Output Projection
        x_smooth = self.output_proj(x_emb)
        
        # Reshape back
        return x_smooth.view(B, T, J, C)

if __name__ == "__main__":
    # 測試
    model = SSMSmoother(input_dim=17*2)
    dummy = torch.randn(2, 71, 17, 2) # 71 frames
    out = model(dummy)
    print(f"SSM Input: {dummy.shape}")
    print(f"SSM Output: {out.shape}")