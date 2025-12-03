import numpy as np
import torch
from torch.utils.data import Dataset

class H36M2DDataset(Dataset):
    def __init__(self, cpn_path, gt_path, seq_len=71, mode='train', stride=10):
        """
        Args:
            cpn_path: CPN 檢測結果的 .npz 路徑
            gt_path: Ground Truth 的 .npz 路徑
            seq_len: 序列長度 (T=71)
            mode: 'train' or 'test'
            stride: 滑動視窗的步長。
                    stride=1 代表: [0~70], [1~71], [2~72]... (資料量最大，訓練最充分)
                    stride=seq_len 代表: [0~70], [71~141]... (資料不重疊)
        """
        self.seq_len = seq_len
        
        if mode == 'train':
            self.subjects = ['S1', 'S5', 'S6', 'S7', 'S8']
            # 訓練時通常 stride=1 或較小的值，以獲得最多樣本
            self.stride = stride 
        else:
            self.subjects = ['S9', 'S11']
            # 測試時通常不重疊，或是 stride=seq_len
            self.stride = seq_len 

        print(f"Loading {mode} data from {self.subjects} with stride={self.stride}...")
        
        # 載入 .npz
        cpn_data = np.load(cpn_path, allow_pickle=True)["positions_2d"].item()
        gt_data = np.load(gt_path, allow_pickle=True)["positions_2d"].item()
        
        self.clips_cpn = []
        self.clips_gt = []
        
        for subj in self.subjects:
            if subj not in cpn_data: continue
            
            for action in cpn_data[subj].keys():
                cpn_cams = cpn_data[subj][action]
                gt_cams = gt_data[subj][action]
                
                for cam_idx in range(len(cpn_cams)):
                    seq_cpn = cpn_cams[cam_idx] 
                    seq_gt = gt_cams[cam_idx]   
                    
                    min_len = min(len(seq_cpn), len(seq_gt))
                    
                    # === 關鍵滑動視窗邏輯 ===
                    # 假設 min_len=100, seq_len=71, stride=1
                    # i 會是 0, 1, 2, ..., 29
                    # clip 0: 0~71
                    # clip 1: 1~72
                    # ...
                    for i in range(0, min_len - seq_len + 1, self.stride):
                        clip_c = seq_cpn[i : i+seq_len]
                        clip_g = seq_gt[i : i+seq_len]
                        
                        self.clips_cpn.append(clip_c)
                        self.clips_gt.append(clip_g)

        print(f"Total {mode} clips: {len(self.clips_cpn)}")

    def __len__(self):
        return len(self.clips_cpn)

    def __getitem__(self, idx):
        input_seq = torch.tensor(self.clips_cpn[idx], dtype=torch.float32)
        target_seq = torch.tensor(self.clips_gt[idx], dtype=torch.float32)
        
        scale_factor = 1000.0
        input_seq /= scale_factor
        target_seq /= scale_factor
        
        return input_seq, target_seq