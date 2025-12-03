import matplotlib.pyplot as plt
import numpy as np
import os

# H3.6M 骨架連接定義
H36M_EDGES = [
    (0, 1), (1, 2), (2, 3),       # Right Leg
    (0, 4), (4, 5), (5, 6),       # Left Leg
    (0, 7), (7, 8), (8, 9), (9, 10), # Spine
    (8, 11), (11, 12), (12, 13),  # Left Arm
    (8, 14), (14, 15), (15, 16)   # Right Arm
]

def plot_skeleton_2d(points, save_path=None, title="Skeleton"):
    """
    繪製單一幀的 2D 骨架
    Args:
        points: (17, 2) numpy array
        save_path: 如果有路徑則存檔，否則顯示
    """
    plt.figure(figsize=(5, 5))
    
    # 畫線 (Edges)
    for (i, j) in H36M_EDGES:
        x = [points[i, 0], points[j, 0]]
        y = [points[i, 1], points[j, 1]]
        plt.plot(x, y, color='blue', linewidth=2)

    # 畫點 (Joints)
    plt.scatter(points[:, 0], points[:, 1], s=20, c='red', zorder=3)

    # 設定
    plt.gca().invert_yaxis() # 影像座標 Y 軸向下
    plt.title(title)
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def save_comparison_plot(input_pose, target_pose, pred_pose, save_dir, epoch):
    """
    比較 Input(CPN), Target(GT), Pred(SSM) 的結果並存檔
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Input (Noisy)", "Prediction (Refined)", "Target (GT)"]
    poses = [input_pose, pred_pose, target_pose]
    
    for ax, pose, title in zip(axes, poses, titles):
        for (i, j) in H36M_EDGES:
            x = [pose[i, 0], pose[j, 0]]
            y = [pose[i, 1], pose[j, 1]]
            ax.plot(x, y, color='blue')
        ax.scatter(pose[:, 0], pose[:, 1], c='red', s=10)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.axis('off')
        
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch}_vis.png"))
    plt.close()