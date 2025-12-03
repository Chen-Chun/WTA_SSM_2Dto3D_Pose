"""
Per-Action Inference Dataset
針對每個動作分別載入和評估的資料集
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from collections import defaultdict

class H36MPerActionDataset(Dataset):
    """
    H36M 資料集 - 支援 Per-Action 評估
    保留 Action 標籤以便分別統計
    """
    def __init__(self, cpn_path, gt_path, seq_len=71, mode='test'):
        """
        Args:
            cpn_path: CPN 檢測結果的 .npz 路徑
            gt_path: Ground Truth 的 .npz 路徑
            seq_len: 序列長度 (T=71)
            mode: 'train' or 'test'
        """
        self.seq_len = seq_len
        
        # H36M 動作名稱映射 (完整15個動作)
        self.action_names = {
            'Directions': 'Directions',
            'Discussion': 'Discussion', 
            'Eating': 'Eating',
            'Greeting': 'Greeting',
            'Phoning': 'Phoning',
            'Photo': 'Photo',
            'Posing': 'Posing',
            'Purchases': 'Purchases',
            'Sitting': 'Sitting',
            'SittingDown': 'SittingDown',
            'Smoking': 'Smoking',
            'Waiting': 'Waiting',
            'WalkDog': 'WalkDog',
            'Walking': 'Walking',
            'WalkTogether': 'WalkTogether'
        }
        
        # 根據論文設定區分 Subject
        if mode == 'train':
            self.subjects = ['S1', 'S5', 'S6', 'S7', 'S8']
        else:
            self.subjects = ['S9', 'S11']  # 測試集
        
        print(f"Loading {mode} data from subjects: {self.subjects}")
        
        # 載入資料
        cpn_data = np.load(cpn_path, allow_pickle=True)["positions_2d"].item()
        gt_data = np.load(gt_path, allow_pickle=True)["positions_2d"].item()
        
        # 儲存所有 clips 及其對應的 action 標籤
        self.clips_cpn = []
        self.clips_gt = []
        self.action_labels = []  # 新增: 記錄每個 clip 的動作標籤
        self.clip_info = []  # 新增: 記錄詳細資訊 (subject, action, camera, frame_idx)
        
        # 統計每個動作的數量
        action_counts = defaultdict(int)
        
        # 解析資料結構
        for subj in self.subjects:
            if subj not in cpn_data:
                continue
            
            for action_key in cpn_data[subj].keys():
                # 提取動作名稱 (去除後綴如 " 1", " 2")
                action_name = self._extract_action_name(action_key)
                
                if action_name not in self.action_names:
                    continue
                
                cpn_cams = cpn_data[subj][action_key]
                gt_cams = gt_data[subj][action_key]
                
                for cam_idx in range(len(cpn_cams)):
                    seq_cpn = cpn_cams[cam_idx]  # (N_frames, 17, 2)
                    seq_gt = gt_cams[cam_idx]
                    
                    # 確保長度一致
                    min_len = min(len(seq_cpn), len(seq_gt))
                    seq_cpn = seq_cpn[:min_len]
                    seq_gt = seq_gt[:min_len]
                    
                    # 滑動視窗切分
                    stride = seq_len  # 測試時不重疊
                    
                    for i in range(0, min_len - seq_len + 1, stride):
                        clip_c = seq_cpn[i : i+seq_len]
                        clip_g = seq_gt[i : i+seq_len]
                        
                        self.clips_cpn.append(clip_c)
                        self.clips_gt.append(clip_g)
                        self.action_labels.append(action_name)
                        
                        # 記錄詳細資訊
                        self.clip_info.append({
                            'subject': subj,
                            'action': action_name,
                            'action_key': action_key,
                            'camera': cam_idx,
                            'frame_start': i,
                            'frame_end': i + seq_len
                        })
                        
                        action_counts[action_name] += 1
        
        print(f"\nTotal {mode} clips: {len(self.clips_cpn)}")
        print(f"\nPer-action clip counts:")
        for action in sorted(self.action_names.values()):
            count = action_counts[action]
            print(f"  {action:15s}: {count:4d} clips")
    
    def _extract_action_name(self, action_key):
        """
        從 action_key 中提取標準動作名稱
        例如: "Directions 1" -> "Directions"
        """
        # 移除數字後綴
        for std_name in self.action_names.keys():
            if action_key.startswith(std_name):
                return std_name
        return action_key.split()[0]  # fallback
    
    def __len__(self):
        return len(self.clips_cpn)
    
    def __getitem__(self, idx):
        """
        返回:
            input_seq: (T, 17, 2) - CPN 輸入
            target_seq: (T, 17, 2) - GT 目標
            action_label: str - 動作名稱
            clip_info: dict - 詳細資訊
        """
        input_seq = torch.tensor(self.clips_cpn[idx], dtype=torch.float32)
        target_seq = torch.tensor(self.clips_gt[idx], dtype=torch.float32)
        
        # 正規化 (與訓練時一致)
        scale_factor = 1000.0
        input_seq /= scale_factor
        target_seq /= scale_factor
        
        return {
            'input': input_seq,
            'target': target_seq,
            'action': self.action_labels[idx],
            'info': self.clip_info[idx]
        }
    
    def get_action_indices(self):
        """
        返回每個動作對應的 clip 索引
        用於分動作統計
        """
        action_indices = defaultdict(list)
        for idx, action in enumerate(self.action_labels):
            action_indices[action].append(idx)
        return action_indices


if __name__ == "__main__":
    # 測試
    dataset = H36MPerActionDataset(
        cpn_path="../../data/data_2d_h36m_cpn_ft_h36m_dbb.npz",
        gt_path="../../data/data_2d_h36m_gt.npz",
        mode='test'
    )
    
    print(f"\n測試第一個樣本:")
    sample = dataset[0]
    print(f"Input shape: {sample['input'].shape}")
    print(f"Target shape: {sample['target'].shape}")
    print(f"Action: {sample['action']}")
    print(f"Info: {sample['info']}")
    
    print(f"\n取得動作索引:")
    action_indices = dataset.get_action_indices()
    for action, indices in sorted(action_indices.items()):
        print(f"{action:15s}: {len(indices)} clips")
