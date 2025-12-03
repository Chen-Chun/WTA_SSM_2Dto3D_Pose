"""
結果視覺化工具
生成圖表以分析 SSM 模型在不同動作上的表現
"""

import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os

# 設定中文字體
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


class ResultVisualizer:
    """
    結果視覺化器
    """
    def __init__(self, results_path):
        """
        Args:
            results_path: per_action_results.json 的路徑
        """
        with open(results_path, 'r', encoding='utf-8') as f:
            self.results = json.load(f)
        
        self.action_order = [
            'Directions', 'Discussion', 'Eating', 'Greeting',
            'Phoning', 'Photo', 'Posing', 'Purchases',
            'Sitting', 'SittingDown', 'Smoking', 'Waiting',
            'WalkDog', 'Walking', 'WalkTogether'
        ]
        
        # 動作名稱縮寫 (用於圖表)
        self.action_abbr = {
            'Directions': 'Dir.',
            'Discussion': 'Disc.',
            'Eating': 'Eat',
            'Greeting': 'Greet',
            'Phoning': 'Phone',
            'Photo': 'Photo',
            'Posing': 'Pose',
            'Purchases': 'Pur.',
            'Sitting': 'Sit.',
            'SittingDown': 'SitD.',
            'Smoking': 'Smoke',
            'Waiting': 'Wait',
            'WalkDog': 'WalkD.',
            'Walking': 'Walk',
            'WalkTogether': 'WalkT.'
        }
    
    def plot_mpjpe_comparison(self, save_path=None):
        """
        繪製 MPJPE 比較圖 (Input vs Refined vs Smoothed)
        """
        actions = []
        input_errors = []
        refined_errors = []
        smoothed_errors = []
        
        for action in self.action_order:
            if action not in self.results['per_action']:
                continue
            
            data = self.results['per_action'][action]
            actions.append(self.action_abbr[action])
            input_errors.append(data['input'])
            refined_errors.append(data['refined'])
            smoothed_errors.append(data['smoothed'])
        
        # 繪圖
        x = np.arange(len(actions))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(16, 6))
        
        bars1 = ax.bar(x - width, input_errors, width, label='Input (HRNet)', 
                       color='#ff6b6b', alpha=0.8)
        bars2 = ax.bar(x, refined_errors, width, label='Refined (ViT+WTA)', 
                       color='#4ecdc4', alpha=0.8)
        bars3 = ax.bar(x + width, smoothed_errors, width, label='Smoothed (ViT+WTA+SSM)', 
                       color='#45b7d1', alpha=0.8)
        
        # 設定標籤
        ax.set_xlabel('Action', fontsize=12, fontweight='bold')
        ax.set_ylabel('MPJPE (mm)', fontsize=12, fontweight='bold')
        ax.set_title('Per-Action MPJPE Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(actions, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # 在柱狀圖上標註數值
        def autolabel(bars):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=7)
        
        autolabel(bars1)
        autolabel(bars2)
        autolabel(bars3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"圖表已儲存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_improvement_analysis(self, save_path=None):
        """
        繪製改善幅度分析圖
        """
        actions = []
        improvement_refined = []
        improvement_smoothed = []
        ssm_additional = []
        
        for action in self.action_order:
            if action not in self.results['per_action']:
                continue
            
            data = self.results['per_action'][action]
            actions.append(self.action_abbr[action])
            improvement_refined.append(data['improvement_refined'])
            improvement_smoothed.append(data['improvement_smoothed'])
            # SSM 額外改善 = Smoothed 改善 - Refined 改善
            ssm_additional.append(data['improvement_smoothed'] - data['improvement_refined'])
        
        x = np.arange(len(actions))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(16, 6))
        
        bars1 = ax.bar(x - width/2, improvement_refined, width, 
                       label='ViT+WTA Improvement', color='#4ecdc4', alpha=0.8)
        bars2 = ax.bar(x + width/2, improvement_smoothed, width, 
                       label='ViT+WTA+SSM Improvement', color='#45b7d1', alpha=0.8)
        
        ax.set_xlabel('Action', fontsize=12, fontweight='bold')
        ax.set_ylabel('MPJPE Improvement (mm)', fontsize=12, fontweight='bold')
        ax.set_title('Per-Action Error Reduction Analysis', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(actions, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"圖表已儲存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_ssm_contribution(self, save_path=None):
        """
        繪製 SSM 貢獻度分析 (Refined vs Smoothed 的差異)
        """
        actions = []
        ssm_contribution = []
        
        for action in self.action_order:
            if action not in self.results['per_action']:
                continue
            
            data = self.results['per_action'][action]
            actions.append(self.action_abbr[action])
            # SSM 貢獻 = Refined MPJPE - Smoothed MPJPE
            contribution = data['refined'] - data['smoothed']
            ssm_contribution.append(contribution)
        
        # 繪圖
        fig, ax = plt.subplots(figsize=(16, 6))
        
        colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in ssm_contribution]
        bars = ax.bar(actions, ssm_contribution, color=colors, alpha=0.7)
        
        ax.set_xlabel('Action', fontsize=12, fontweight='bold')
        ax.set_ylabel('SSM Contribution (mm)', fontsize=12, fontweight='bold')
        ax.set_title('SSM Additional Error Reduction per Action', fontsize=14, fontweight='bold')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # 標註數值
        for i, (bar, val) in enumerate(zip(bars, ssm_contribution)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.2f}',
                   ha='center', va='bottom' if val > 0 else 'top',
                   fontsize=9, fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"圖表已儲存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_error_distribution(self, save_path=None):
        """
        繪製誤差分佈箱型圖
        """
        input_data = []
        refined_data = []
        smoothed_data = []
        labels = []
        
        for action in self.action_order:
            if action not in self.results['per_action']:
                continue
            
            data = self.results['per_action'][action]
            labels.append(self.action_abbr[action])
            input_data.append(data['input'])
            refined_data.append(data['refined'])
            smoothed_data.append(data['smoothed'])
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        positions = np.arange(len(labels))
        bp1 = ax.boxplot([input_data], positions=[0], widths=0.6, 
                         patch_artist=True, showmeans=True)
        bp2 = ax.boxplot([refined_data], positions=[1], widths=0.6, 
                         patch_artist=True, showmeans=True)
        bp3 = ax.boxplot([smoothed_data], positions=[2], widths=0.6, 
                         patch_artist=True, showmeans=True)
        
        # 設定顏色
        for patch in bp1['boxes']:
            patch.set_facecolor('#ff6b6b')
        for patch in bp2['boxes']:
            patch.set_facecolor('#4ecdc4')
        for patch in bp3['boxes']:
            patch.set_facecolor('#45b7d1')
        
        ax.set_ylabel('MPJPE (mm)', fontsize=12, fontweight='bold')
        ax.set_title('Error Distribution Across All Actions', fontsize=14, fontweight='bold')
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['Input', 'Refined', 'Smoothed'])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"圖表已儲存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_all_plots(self, output_dir):
        """
        生成所有圖表
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n生成視覺化圖表...")
        
        self.plot_mpjpe_comparison(
            os.path.join(output_dir, '1_mpjpe_comparison.png')
        )
        
        self.plot_improvement_analysis(
            os.path.join(output_dir, '2_improvement_analysis.png')
        )
        
        self.plot_ssm_contribution(
            os.path.join(output_dir, '3_ssm_contribution.png')
        )
        
        self.plot_error_distribution(
            os.path.join(output_dir, '4_error_distribution.png')
        )
        
        print(f"\n所有圖表已儲存至: {output_dir}")


def main():
    """
    主函數
    """
    results_path = "./outputs/inference_results/per_action_results.json"
    output_dir = "./outputs/inference_results/visualizations"
    
    if not os.path.exists(results_path):
        print(f"錯誤: 找不到結果檔案 {results_path}")
        print("請先執行 inference.py 生成結果")
        return
    
    print("="*80)
    print("結果視覺化工具")
    print("="*80)
    
    visualizer = ResultVisualizer(results_path)
    visualizer.generate_all_plots(output_dir)
    
    print("\n視覺化完成!")


if __name__ == "__main__":
    main()
