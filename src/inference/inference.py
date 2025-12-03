"""
Per-Action Inference Script
針對每個動作分別評估模型效果
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from collections import defaultdict
import os
import json
from tqdm import tqdm

# 假設您的模型檔案在 src/ 目錄下
from src.train.pipeline_demo import ThesisModel
from inference_dataset import H36MPerActionDataset


class PerActionEvaluator:
    """
    Per-Action 評估器
    """
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
        
        # H36M 15個動作的標準順序 (與論文表格一致)
        self.action_order = [
            'Directions', 'Discussion', 'Eating', 'Greeting',
            'Phoning', 'Photo', 'Posing', 'Purchases',
            'Sitting', 'SittingDown', 'Smoking', 'Waiting',
            'WalkDog', 'Walking', 'WalkTogether'
        ]
    
    def compute_mpjpe(self, pred, target, scale=1000.0):
        """
        計算 MPJPE (單位: mm)
        Args:
            pred: (B, T, 17, 2) or (B, 17, 2)
            target: 同 pred
            scale: 還原尺度
        Returns:
            mpjpe: float (mm)
        """
        # 還原尺度
        pred = pred * scale
        target = target * scale
        
        # 計算歐式距離
        dist = torch.norm(pred - target, p=2, dim=-1)  # (B, T, 17) or (B, 17)
        
        # 平均所有維度
        mpjpe = dist.mean().item()
        return mpjpe
    
    @torch.no_grad()
    def evaluate_per_action(self, dataloader, dataset):
        """
        針對每個動作分別評估
        
        Returns:
            results: dict - 包含每個動作的 MPJPE
        """
        # 初始化統計字典
        action_errors = defaultdict(list)
        action_errors_refined = defaultdict(list)
        action_errors_smoothed = defaultdict(list)
        
        print("\n開始 Inference...")
        
        for batch in tqdm(dataloader, desc="Evaluating"):
            inputs = batch['input'].to(self.device)  # (B, T, 17, 2)
            targets = batch['target'].to(self.device)
            actions = batch['action']  # List of strings
            
            # 前向傳播
            outputs = self.model(inputs)
            
            refined_seq = outputs['refined_seq']  # (B, T, 17, 2)
            smoothed_seq = outputs['smoothed_seq']  # (B, T, 17, 2)
            
            # 計算每個樣本的 MPJPE
            batch_size = inputs.size(0)
            for i in range(batch_size):
                action = actions[i]
                
                # Input MPJPE (baseline)
                input_mpjpe = self.compute_mpjpe(
                    inputs[i:i+1], 
                    targets[i:i+1]
                )
                action_errors[action].append(input_mpjpe)
                
                # Refined MPJPE (ViT + WTA)
                refined_mpjpe = self.compute_mpjpe(
                    refined_seq[i:i+1],
                    targets[i:i+1]
                )
                action_errors_refined[action].append(refined_mpjpe)
                
                # Smoothed MPJPE (ViT + WTA + SSM)
                smoothed_mpjpe = self.compute_mpjpe(
                    smoothed_seq[i:i+1],
                    targets[i:i+1]
                )
                action_errors_smoothed[action].append(smoothed_mpjpe)
        
        # 計算每個動作的平均 MPJPE
        results = {
            'per_action': {},
            'average': {}
        }
        
        all_input_errors = []
        all_refined_errors = []
        all_smoothed_errors = []
        
        for action in self.action_order:
            if action not in action_errors:
                continue
            
            input_mean = np.mean(action_errors[action])
            refined_mean = np.mean(action_errors_refined[action])
            smoothed_mean = np.mean(action_errors_smoothed[action])
            
            results['per_action'][action] = {
                'input': input_mean,
                'refined': refined_mean,
                'smoothed': smoothed_mean,
                'improvement_refined': input_mean - refined_mean,
                'improvement_smoothed': input_mean - smoothed_mean,
                'num_samples': len(action_errors[action])
            }
            
            all_input_errors.extend(action_errors[action])
            all_refined_errors.extend(action_errors_refined[action])
            all_smoothed_errors.extend(action_errors_smoothed[action])
        
        # 計算總平均
        results['average'] = {
            'input': np.mean(all_input_errors),
            'refined': np.mean(all_refined_errors),
            'smoothed': np.mean(all_smoothed_errors),
            'improvement_refined': np.mean(all_input_errors) - np.mean(all_refined_errors),
            'improvement_smoothed': np.mean(all_input_errors) - np.mean(all_smoothed_errors)
        }
        
        return results
    
    def print_results(self, results):
        """
        以論文格式打印結果
        """
        print("\n" + "="*80)
        print("Per-Action MPJPE Results (單位: mm)")
        print("="*80)
        
        # 打印表頭
        print(f"{'Action':<15} | {'Input':<10} | {'Refined':<10} | {'Smoothed':<10} | {'Δ Refined':<10} | {'Δ Smoothed':<10} | {'Samples':<8}")
        print("-" * 100)
        
        # 打印每個動作
        for action in self.action_order:
            if action not in results['per_action']:
                continue
            
            data = results['per_action'][action]
            print(f"{action:<15} | "
                  f"{data['input']:>9.2f} | "
                  f"{data['refined']:>9.2f} | "
                  f"{data['smoothed']:>9.2f} | "
                  f"{data['improvement_refined']:>9.2f} | "
                  f"{data['improvement_smoothed']:>9.2f} | "
                  f"{data['num_samples']:>7d}")
        
        # 打印平均
        print("-" * 100)
        avg = results['average']
        print(f"{'Average':<15} | "
              f"{avg['input']:>9.2f} | "
              f"{avg['refined']:>9.2f} | "
              f"{avg['smoothed']:>9.2f} | "
              f"{avg['improvement_refined']:>9.2f} | "
              f"{avg['improvement_smoothed']:>9.2f} |")
        print("="*80)
        
        # 打印關鍵指標
        print(f"\n關鍵結果:")
        print(f"  平均 Input MPJPE:    {avg['input']:.2f} mm")
        print(f"  平均 Refined MPJPE:  {avg['refined']:.2f} mm (改善 {avg['improvement_refined']:.2f} mm)")
        print(f"  平均 Smoothed MPJPE: {avg['smoothed']:.2f} mm (改善 {avg['improvement_smoothed']:.2f} mm)")
        print(f"  SSM 額外改善:        {avg['refined'] - avg['smoothed']:.2f} mm")
    
    def save_results(self, results, save_path):
        """
        儲存結果到 JSON 檔案
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n結果已儲存至: {save_path}")
    
    def generate_latex_table(self, results):
        """
        生成 LaTeX 表格代碼 (論文用)
        """
        print("\n" + "="*80)
        print("LaTeX Table Code (可直接複製到論文)")
        print("="*80)
        
        # 分成4個表格 (與論文一致)
        action_groups = [
            ['Directions', 'Discussion', 'Eating', 'Greeting'],
            ['Phoning', 'Photo', 'Posing', 'Purchases'],
            ['Sitting', 'SittingDown', 'Smoking', 'Waiting'],
            ['WalkDog', 'Walking', 'WalkTogether']
        ]
        
        for group_idx, actions in enumerate(action_groups, 1):
            print(f"\n% 表 {group_idx}")
            print("\\begin{table}[h]")
            print("\\centering")
            print("\\begin{tabular}{|l|c|c|c|}")
            print("\\hline")
            print("Action & Input & Refined & Smoothed \\\\")
            print("\\hline")
            
            for action in actions:
                if action not in results['per_action']:
                    continue
                data = results['per_action'][action]
                # 縮寫動作名稱 (與論文一致)
                short_name = action[:4] if len(action) > 6 else action
                print(f"{short_name} & "
                      f"{data['input']:.1f} & "
                      f"{data['refined']:.1f} & "
                      f"{data['smoothed']:.1f} \\\\")
            
            print("\\hline")
            print("\\end{tabular}")
            print("\\end{table}")
        
        # 平均值表格
        print(f"\n% 平均值")
        avg = results['average']
        print(f"Average & {avg['input']:.1f} & {avg['refined']:.1f} & {avg['smoothed']:.1f}")


def main():
    """
    主函數
    """
    # 設定參數
    CONFIG = {
        'cpn_path': "../../data/data_2d_h36m_cpn_ft_h36m_dbb.npz",
        'gt_path': "../../data/data_2d_h36m_gt.npz",
        'model_path': "./outputs/checkpoints/best_model.pth",
        'batch_size': 32,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': './outputs/inference_results'
    }
    
    print("="*80)
    print("Per-Action Inference for SSM Model")
    print("="*80)
    print(f"Device: {CONFIG['device']}")
    print(f"Model: {CONFIG['model_path']}")
    
    # 載入資料集
    print("\n載入測試資料集...")
    dataset = H36MPerActionDataset(
        cpn_path=CONFIG['cpn_path'],
        gt_path=CONFIG['gt_path'],
        seq_len=71,
        mode='test'
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 載入模型
    print("\n載入模型...")
    model = ThesisModel()
    
    if os.path.exists(CONFIG['model_path']):
        checkpoint = torch.load(CONFIG['model_path'], map_location=CONFIG['device'])
        model.load_state_dict(checkpoint)
        print(f"成功載入模型: {CONFIG['model_path']}")
    else:
        print(f"警告: 模型檔案不存在 ({CONFIG['model_path']})")
        print("將使用隨機初始化的模型進行測試")
    
    # 建立評估器
    evaluator = PerActionEvaluator(model, device=CONFIG['device'])
    
    # 執行評估
    results = evaluator.evaluate_per_action(dataloader, dataset)
    
    # 打印結果
    evaluator.print_results(results)
    
    # 儲存結果
    save_path = os.path.join(CONFIG['save_dir'], 'per_action_results.json')
    evaluator.save_results(results, save_path)
    
    # 生成 LaTeX 表格
    evaluator.generate_latex_table(results)
    
    print("\n" + "="*80)
    print("Inference 完成!")
    print("="*80)


if __name__ == "__main__":
    main()
