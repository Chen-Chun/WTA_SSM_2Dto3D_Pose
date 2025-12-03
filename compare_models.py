import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import json
import numpy as np

from src.dataset.h36m_dataset import H36M2DDataset
from src.train.pipeline_demo import ThesisModel
from src.models.loss_functions import ThesisLoss
from src.trainer import Trainer
from src.utils.logger import setup_logger
# ==== 在所有 torch / numpy / matplotlib 之前 ====
# 建議：先把 thread 數壓到 1，通常就不會亂開一堆 thread 互咬
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# 如果你只想「錯誤不要跳出」，接受官方說的風險，可以多加這行：
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ===========================================
# --- 實驗設定 ---
CONFIG = {
    'cpn_path': "./data/data_2d_h36m_cpn_ft_h36m_dbb.npz",
    'gt_path': "./data/data_2d_h36m_gt.npz",
    'batch_size': 128,
    'lr': 1e-4,
    'epochs': 30,
    'seq_len': 71,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'base_save_dir': './outputs/ablation_study_stride10_b128_ep30'
}

def run_experiment(mode):
    """
    執行單一模式的訓練實驗，支援中斷後接續訓練 (resume)
    mode: 'parallel' (並行分支) 或 'serial' (串聯注入)
    """
    # 1. 準備存檔路徑
    save_dir = os.path.join(CONFIG['base_save_dir'], mode)
    os.makedirs(save_dir, exist_ok=True)

    # 檔名統一集中管理
    log_path         = os.path.join(save_dir, f"train_{mode}.log")
    history_path     = os.path.join(save_dir, "history.json")
    checkpoint_path  = os.path.join(save_dir, "last_checkpoint.pth")  # 用來 resume
    best_model_path  = os.path.join(save_dir, "best_model.pth")       # 用來推論

    # 2. 初始化 Logger
    logger = setup_logger(save_dir, filename=os.path.basename(log_path))
    logger.info(f"========================================")
    logger.info(f"   Starting Experiment: {mode.upper()}")
    logger.info(f"========================================")

    # 3. 準備數據
    train_dataset = H36M2DDataset(
        CONFIG['cpn_path'],
        CONFIG['gt_path'],
        seq_len=CONFIG['seq_len'],
        mode='train'
    )
    val_dataset = H36M2DDataset(
        CONFIG['cpn_path'],
        CONFIG['gt_path'],
        seq_len=CONFIG['seq_len'],
        mode='test'
    )

    num_workers = 0 if os.name == 'nt' else 4
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=num_workers
    )

    # 4. 初始化模型 / Loss / Optimizer / Scheduler
    logger.info(f"Building Model with mode='{mode}'...")
    model = ThesisModel(mode=mode).to(CONFIG['device'])
    criterion = ThesisLoss().to(CONFIG['device'])
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # 5. 準備歷史紀錄 (如果 history.json 已存在就讀進來)
    history = {
        'epoch': [],
        'train_loss': [],
        'val_mpjpe': []
    }
    if os.path.exists(history_path):
        try:
            with open(history_path, "r") as f:
                old_hist = json.load(f)
            # 用舊的覆蓋預設 keys（防止缺 key）
            for k in history.keys():
                if k in old_hist:
                    history[k] = old_hist[k]
            logger.info(f"Loaded existing history from {history_path}")
        except Exception as e:
            logger.warning(f"Failed to load history.json: {e}")

    # 6. 檢查是否有 checkpoint（支援 resume）
    start_epoch = 1
    best_mpjpe = float('inf')

    if os.path.exists(checkpoint_path):
        logger.info(f"Found checkpoint: {checkpoint_path}, loading...")
        ckpt = torch.load(checkpoint_path, map_location=CONFIG['device'])

        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])

        best_mpjpe = ckpt.get('best_mpjpe', float('inf'))
        last_epoch = ckpt.get('epoch', 0)
        start_epoch = last_epoch + 1

        logger.info(
            f"Resume from epoch {last_epoch} "
            f"(next = {start_epoch}), best MPJPE = {best_mpjpe:.4f}"
        )

        # 如果已經訓練到或超過設定 epoch，就直接回傳 history
        if start_epoch > CONFIG['epochs']:
            logger.info("Training already finished for this mode. Skip training.")
            return history
    else:
        logger.info("No checkpoint found. Start training from scratch.")

    # 7. 建立 Trainer（重用你的原本邏輯）
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config={'save_dir': save_dir, **CONFIG},
        logger=logger
    )

    # 8. 主訓練迴圈
    for epoch in range(start_epoch, CONFIG['epochs'] + 1):
        # Train
        train_loss, _ = trainer.train_one_epoch(epoch)

        # Validate
        _, _, val_smooth = trainer.validate(epoch)

        # Scheduler update
        scheduler.step()

        # 更新歷史紀錄
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['val_mpjpe'].append(val_smooth)

        logger.info(
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val MPJPE: {val_smooth:.2f}"
        )

        # 9. 儲存 best model（給之後推論用）
        if val_smooth < best_mpjpe:
            best_mpjpe = val_smooth
            torch.save(model.state_dict(), best_model_path)
            logger.info(
                f"  -> New best model saved (epoch {epoch}, "
                f"MPJPE={best_mpjpe:.2f})"
            )

        # 10. 每個 epoch 都存一次「最新」 checkpoint（給 resume 用）
        ckpt = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_mpjpe': best_mpjpe,
        }
        torch.save(ckpt, checkpoint_path)

        # 11. 同步更新 history.json
        with open(history_path, "w") as f:
            json.dump(history, f)

    return history


def plot_comparison(hist_p, hist_s):
    """畫出兩者的比較圖"""
    epochs = hist_p['epoch']
    
    plt.figure(figsize=(12, 5))
    
    # Subplot 1: MPJPE 比較
    plt.subplot(1, 2, 1)
    plt.plot(epochs, hist_p['val_mpjpe'], label='Parallel (Branch)', marker='o', color='blue', linestyle='--')
    plt.plot(epochs, hist_s['val_mpjpe'], label='Serial (WTA->SSM)', marker='s', color='red', linewidth=2)
    plt.title("Validation MPJPE Comparison")
    plt.xlabel("Epochs")
    plt.ylabel("MPJPE (Pixels)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Subplot 2: Loss 比較 (看收斂速度)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, hist_p['train_loss'], label='Parallel Loss', color='blue', alpha=0.6)
    plt.plot(epochs, hist_s['train_loss'], label='Serial Loss', color='red', alpha=0.6)
    plt.title("Training Loss Convergence")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    save_path = os.path.join(CONFIG['base_save_dir'], "ablation_result.png")
    plt.savefig(save_path)
    print(f"\n[Result] Comparison plot saved to: {save_path}")
    plt.show()

if __name__ == "__main__":
    # 確保輸出目錄存在
    os.makedirs(CONFIG['base_save_dir'], exist_ok=True)
    
    print(">>> Running Ablation Study: Parallel vs Serial Architecture <<<")
    
    # 1. 訓練並行模型 (Baseline)
    print("\n[1/2] Training Parallel Model...")
    history_parallel = run_experiment('parallel')
    
    # 2. 訓練串聯模型 (Proposed)
    print("\n[2/2] Training Serial Model (WTA Injection)...")
    history_serial = run_experiment('serial')
    
    # 3. 繪製結果
    print("\n[3/3] Plotting Results...")
    plot_comparison(history_parallel, history_serial)
    
    print("\nDone! Check the 'outputs/ablation_study' folder for logs and models.")