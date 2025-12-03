import torch
import torch.nn as nn
import torch.nn.functional as F

class ThesisLoss(nn.Module):
    """
    實現論文 3.4 章節公式 (7) ~ (14) 的損失函數
    L_total = L_rec + L_bes + λ1*L_bone + λ2*L_sym + λ3*L_angle + λ4*L_center
    """
    def __init__(self, lambda_bone=5.0, lambda_sym=1.0, lambda_angle=0.5, lambda_center=1.0):
        super().__init__()
        self.lambda_bone = lambda_bone
        self.lambda_sym = lambda_sym
        self.lambda_angle = lambda_angle
        self.lambda_center = lambda_center
        
        # --- H36M 骨架拓樸定義 (基於論文表 3-2) ---
        # 0:Pelvis, 1:RHip, 2:RKnee, 3:RAnkle, 4:LHip, 5:LKnee, 6:LAnkle
        # 7:Spine, 8:Thorax, 9:Neck, 10:Head
        # 11:LShoulder, 12:LElbow, 13:LWrist, 14:RShoulder, 15:RElbow, 16:RWrist
        
        # 骨頭連接對 (Parent, Child)
        self.bone_pairs = [
            (0, 1), (1, 2), (2, 3),       # Right Leg
            (0, 4), (4, 5), (5, 6),       # Left Leg
            (0, 7), (7, 8), (8, 9), (9, 10), # Spine to Head
            (8, 11), (11, 12), (12, 13),  # Left Arm
            (8, 14), (14, 15), (15, 16)   # Right Arm
        ]
        
        # 左右對稱關節對 (Left, Right)
        self.sym_pairs = [
            (4, 1),   # Hips
            (5, 2),   # Knees
            (6, 3),   # Ankles
            (11, 14), # Shoulders
            (12, 15), # Elbows
            (13, 16)  # Wrists
        ]
        
        # 構成角度的三個點 (A, B, C) -> 向量 BA 與 BC 的夾角
        # 例如: 膝蓋角度 (Hip, Knee, Ankle)
        self.angle_triplets = [
            (1, 2, 3),   # R Leg
            (4, 5, 6),   # L Leg
            (11, 12, 13),# L Arm
            (14, 15, 16),# R Arm
            (0, 7, 8),   # Spine
            (7, 8, 9)    # Neck
        ]

    def forward(self, pred_seq, target_seq, best_frame_pred, best_frame_target, valid_mask=None):
        """
        計算總 Loss
        Args:
            pred_seq: (B, T, 17, 2) - 模型重建/平滑後的序列 (x_hat)
            target_seq: (B, T, 17, 2) - Ground Truth 序列 (y)
            best_frame_pred: (B, 1, 17, 2) - WTA 選出的預測關鍵幀
            best_frame_target: (B, 1, 17, 2) - 對應的 GT 關鍵幀
            valid_mask: (B, T, 17) - 可選，處理遮擋或缺失數據的 Mask
        """
        # 1. Reconstruction Loss (L_rec) - 公式 (8)
        # 計算所有幀的 MSE
        l_rec = F.mse_loss(pred_seq, target_seq)
        
        # 2. Best Selector Loss (L_bes) - 公式 (10)
        # 只計算 WTA 選出的那一幀與 GT 的誤差
        l_bes = F.mse_loss(best_frame_pred, best_frame_target)
        
        # 3. Bone Length Loss (L_bone) - 公式 (11)
        l_bone = self.calculate_bone_loss(pred_seq, target_seq)
        
        # 4. Symmetry Loss (L_sym) - 公式 (12)
        l_sym = self.calculate_sym_loss(pred_seq)
        
        # 5. Angle Loss (L_angle) - 公式 (13)
        l_angle = self.calculate_angle_loss(pred_seq, target_seq)
        
        # 6. Center Loss (L_center) - 公式 (14)
        # 約束根節點(Pelvis)的位移一致性
        center_pred = pred_seq[:, :, 0, :] # Index 0 is Pelvis
        center_target = target_seq[:, :, 0, :]
        l_center = F.mse_loss(center_pred, center_target)
        
        # 總 Loss - 公式 (7)
        total_loss = l_rec + l_bes + \
                     self.lambda_bone * l_bone + \
                     self.lambda_sym * l_sym + \
                     self.lambda_angle * l_angle + \
                     self.lambda_center * l_center
                     
        return total_loss, {
            "l_rec": l_rec, "l_bes": l_bes, "l_bone": l_bone,
            "l_sym": l_sym, "l_angle": l_angle, "l_center": l_center
        }

    def calculate_bone_loss(self, pred, target):
        """計算骨長一致性誤差"""
        loss = 0
        for (i, j) in self.bone_pairs:
            # 預測的骨長
            dist_pred = torch.norm(pred[:, :, i] - pred[:, :, j], p=2, dim=-1)
            # GT 的骨長
            dist_gt = torch.norm(target[:, :, i] - target[:, :, j], p=2, dim=-1)
            # 差異的平方
            loss += torch.mean((dist_pred - dist_gt) ** 2)
        return loss / len(self.bone_pairs)

    def calculate_sym_loss(self, pred):
        """計算左右對稱性 (到骨盆中心的距離應相近)"""
        # 假設骨盆(Root)已經正規化到原點，或者我們取 Index 0 作為中心
        center = pred[:, :, 0:1, :] # (B, T, 1, 2)
        loss = 0
        for (left_idx, right_idx) in self.sym_pairs:
            dist_l = torch.norm(pred[:, :, left_idx] - center[:, :, 0], p=2, dim=-1)
            dist_r = torch.norm(pred[:, :, right_idx] - center[:, :, 0], p=2, dim=-1)
            loss += torch.mean((dist_l - dist_r) ** 2)
        return loss / len(self.sym_pairs)

    def calculate_angle_loss(self, pred, target):
        """計算關節角度誤差 (Cosine Similarity 差異)"""
        loss = 0
        # 為了避免除以零，加一個 epsilon
        eps = 1e-8
        
        for (a, b, c) in self.angle_triplets:
            # 向量 BA 和 BC
            def get_cos_angle(seq, idx_a, idx_b, idx_c):
                vec_ba = seq[:, :, idx_a] - seq[:, :, idx_b]
                vec_bc = seq[:, :, idx_c] - seq[:, :, idx_b]
                norm_ba = torch.norm(vec_ba, p=2, dim=-1, keepdim=True) + eps
                norm_bc = torch.norm(vec_bc, p=2, dim=-1, keepdim=True) + eps
                # Cosine similarity
                cos_angle = torch.sum(vec_ba * vec_bc, dim=-1, keepdim=True) / (norm_ba * norm_bc)
                return cos_angle

            cos_pred = get_cos_angle(pred, a, b, c)
            cos_gt = get_cos_angle(target, a, b, c)
            
            # 論文公式 (13): (cos_hat - cos)^2
            loss += torch.mean((cos_pred - cos_gt) ** 2)
            
        return loss / len(self.angle_triplets)