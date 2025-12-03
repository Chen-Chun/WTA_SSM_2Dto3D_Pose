import torch
import torch.nn as nn
from src.models.vit_wta_ae import ViTAutoEncoder, ViTConfig, WTASelector
from src.models.mamba_ssm import SSMSmoother

class ThesisModel(nn.Module):
    def __init__(self, mode='parallel'):
        """
        Args:
            mode: 'parallel' (並行, 原本的寫法) 或 'serial' (串聯, 論文概念)
        """
        super().__init__()
        self.mode = mode
        
        # 1. 2D 骨架重建模組
        self.vit_config = ViTConfig()
        self.vit_ae = ViTAutoEncoder(self.vit_config)
        self.wta = WTASelector()
        
        # 2. 狀態空間模型 (SSM)
        # 如果是 Serial 模式，SSM 的輸入會融合 WTA 的資訊，但維度不變
        # 因為我們是用 "加法" (Addition) 來融合，所以 input_dim 維持 34
        self.ssm = SSMSmoother(input_dim=34, hidden_dim=64, num_layers=2)
        
    def forward(self, x):
        # x: (B, 71, 17, 2)
        
        # Step 1: ViT 重建 (共用)
        x_refined = self.vit_ae(x)
        
        # Step 2: WTA 選擇 (共用)
        # best_frame: (B, 1, 17, 2)
        best_frame, best_indices = self.wta(x_refined)
        
        # Step 3: 根據模式決定 SSM 的輸入
        if self.mode == 'parallel':
            # --- 並行模式 (Parallel) ---
            # SSM 看不到 WTA 的結果，它只看 ViT 的輸出
            ssm_input = x_refined
            
        elif self.mode == 'serial':
            # --- 串聯模式 (Serial) ---
            # 關鍵技巧：Broadcasting (廣播)
            # 我們把 WTA 選出的 "最佳幀" (1幀) 複製 71 次，疊加到序列上
            # 意義：讓序列中的每一幀都知道 "最佳幀長怎樣"，以此為基準進行平滑
            
            # best_frame: (B, 1, 17, 2) -> 廣播成 (B, 71, 17, 2)
            best_frame_expanded = best_frame.expand(-1, 71, -1, -1)
            
            # 融合策略：相加 (或是可以 Concat，但 Concat 要改 SSM input_dim)
            # 這裡選用相加，概念類似 Residual Connection
            ssm_input = x_refined + best_frame_expanded

        # Step 4: SSM 平滑
        x_smoothed = self.ssm(ssm_input)
        
        return {
            "refined_seq": x_refined,
            "best_frame": best_frame,
            "best_idx": best_indices,
            "smoothed_seq": x_smoothed
        }

# import torch
# import torch.nn as nn
# from src.models.vit_wta_ae import ViTAutoEncoder, ViTConfig, WTASelector
# from src.models.mamba_ssm import SSMSmoother

# class ThesisModel(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
        
#         # 1. 2D 骨架重建模組 (ViT + WTA)
#         self.vit_config = ViTConfig()
#         self.vit_ae = ViTAutoEncoder(self.vit_config)
#         self.wta = WTASelector()
        
#         # 2. 狀態空間模型模組 (SSM)
#         # 輸入維度 = 17 joints * 2 coords = 34
#         self.ssm = SSMSmoother(input_dim=34, hidden_dim=64, num_layers=2)
        
#     def forward(self, x):
#         """
#         x: (B, T, 17, 2) - 原始 HRNet 輸出的 2D 骨架序列
#         """
#         # Step 1: ViT Reconstruct (修正偏差)
#         x_refined = self.vit_ae(x) # (B, T, 17, 2)
        
#         # Step 2: WTA Select (選出最佳幀)
#         # 論文中，WTA 用於訓練時的 Loss 計算以及找出最佳幀。
#         # 在資料流中，我們通常會保留整個序列給 SSM 做平滑，
#         # 但會標記出 best_frame 用於後續 3D 轉換的中心參考。
#         best_frame, best_indices = self.wta(x_refined)
        
#         # Step 3: SSM Smoothing (時序平滑)
#         # 將重建後的序列放入 SSM 進行時序建模，消除抖動
#         x_smoothed = self.ssm(x_refined) # (B, T, 17, 2)
        
#         return {
#             "refined_seq": x_refined,   # ViT 重建結果
#             "best_frame": best_frame,   # WTA 選出的最佳幀 (可用於 3D Uplift 的主要輸入)
#             "best_idx": best_indices,   # 最佳幀的索引
#             "smoothed_seq": x_smoothed  # SSM 平滑後的最終 2D 序列 (準備進入 3D Transformer)
#         }

# # 模擬運行
# if __name__ == "__main__":
#     # 假設 Batch Size = 4, Frames = 71 (論文設定), Joints = 17
#     input_skeleton = torch.randn(4, 71, 17, 2)
    
#     model = ThesisModel()
#     output = model(input_skeleton)
    
#     print("=== 模型輸出資訊 ===")
#     print(f"1. Refined Sequence Shape: {output['refined_seq'].shape}")
#     print(f"2. WTA Best Frame Shape:   {output['best_frame'].shape}")
#     print(f"   Selected Indices:       {output['best_idx'].tolist()}")
#     print(f"3. SSM Smoothed Seq Shape: {output['smoothed_seq'].shape}")
    
#     print("\n論文架構實現完成：")
#     print("HRNet(Input) -> ViT-AE(Refine) -> WTA(Select) -> SSM(Smooth) -> Ready for 3D Uplift")