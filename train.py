import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import yaml
import argparse
from datetime import datetime

# 載入模組
from src.dataset.h36m_dataset import H36M2DDataset
from src.models.vit_wta_ae import ViTAutoEncoder
from src.models.mamba_ssm import SSMSmoother
from src.models.loss_functions import ThesisLoss
from src.trainer import Trainer
from src.utils.logger import setup_logger
from src.train.pipeline_demo import ThesisModel

# 預設配置
DEFAULT_CONFIG = {
    'cpn_path': "./data/train/data_2d_h36m_cpn_ft_h36m_dbb.npz",
    'gt_path': "./data/train/data_2d_h36m_gt.npz",
    'batch_size': 32,
    'lr': 1e-4,
    'epochs': 50,
    'seq_len': 71,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    # 使用時間戳記當作實驗名稱，避免覆蓋舊的 log
    'save_dir': f'./outputs/exp_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
}

def main():
    # 1. Setup
    cfg = DEFAULT_CONFIG
    os.makedirs(cfg['save_dir'], exist_ok=True)
    
    # 設定 Logger
    logger = setup_logger(cfg['save_dir'])
    logger.info(f"Experiment directory: {cfg['save_dir']}")
    logger.info("Configuration Loaded.")

    # 2. Dataset
    logger.info("Loading Datasets...")
    train_dataset = H36M2DDataset(cfg['cpn_path'], cfg['gt_path'], seq_len=cfg['seq_len'], mode='train')
    val_dataset = H36M2DDataset(cfg['cpn_path'], cfg['gt_path'], seq_len=cfg['seq_len'], mode='test')
    
    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=4)

    # 3. Model & Loss
    logger.info(f"Initializing Model on {cfg['device']}...")
    model = ThesisModel().to(cfg['device'])
    
    criterion = ThesisLoss().to(cfg['device'])
    
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    # 4. Trainer (現在包含 TensorBoard)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=cfg,
        logger=logger
    )

    # 5. Start
    logger.info("Start Training Process...")
    trainer.fit()
    
    logger.info(f"Training Finished. Best Model saved at: {os.path.join(cfg['save_dir'], 'best_model.pth')}")
    logger.info(f"To view logs, run: tensorboard --logdir={cfg['save_dir']}/runs")

if __name__ == "__main__":
    main()