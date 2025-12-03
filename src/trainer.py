import torch
import os
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter  # 新增 TensorBoard
from src.utils.visualization import save_comparison_plot

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, config, logger):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.logger = logger
        self.device = config['device']
        self.best_val_err = float('inf')
        
        # 初始化 TensorBoard Writer
        # log 會存在 save_dir/runs 下
        log_dir = os.path.join(config['save_dir'], 'runs')
        self.writer = SummaryWriter(log_dir=log_dir)

    def compute_mpjpe(self, pred, target, scale=1000.0):
        """計算 MPJPE (Pixel)"""
        pred = pred * scale
        target = target * scale
        dist = torch.norm(pred - target, p=2, dim=-1)
        return dist.mean().item()

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        total_mpjpe = 0
        
        for batch_idx, (input_seq, target_seq) in enumerate(self.train_loader):
            input_seq, target_seq = input_seq.to(self.device), target_seq.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward
            outputs = self.model(input_seq)
            
            # Prepare WTA Target
            best_indices = outputs['best_idx']
            B, T, J, C = target_seq.shape
            idx_expanded = best_indices.view(B, 1, 1, 1).expand(B, 1, J, C)
            best_frame_target = torch.gather(target_seq, 1, idx_expanded)
            
            # Loss Calculation
            loss_main, _ = self.criterion(
                pred_seq=outputs['refined_seq'], 
                target_seq=target_seq,
                best_frame_pred=outputs['best_frame'],
                best_frame_target=best_frame_target
            )
            loss_ssm = F.mse_loss(outputs['smoothed_seq'], target_seq)
            final_loss = loss_main + loss_ssm
            
            # Backward
            final_loss.backward()
            self.optimizer.step()
            
            loss_val = final_loss.item()
            total_loss += loss_val
            mpjpe_val = self.compute_mpjpe(outputs['smoothed_seq'], target_seq)
            total_mpjpe += mpjpe_val
            
            # TensorBoard: 記錄每個 Step 的 Loss (曲線更平滑詳細)
            global_step = (epoch - 1) * len(self.train_loader) + batch_idx
            self.writer.add_scalar('Train/Step_Loss', loss_val, global_step)
            
            if batch_idx % 50 == 0:
                self.logger.info(f"Epoch {epoch} | Batch {batch_idx} | Loss: {loss_val:.4f}")

        avg_loss = total_loss / len(self.train_loader)
        avg_mpjpe = total_mpjpe / len(self.train_loader)
        
        # TensorBoard: 記錄每個 Epoch 的平均 Loss
        self.writer.add_scalar('Train/Epoch_Loss', avg_loss, epoch)
        self.writer.add_scalar('Train/Epoch_MPJPE', avg_mpjpe, epoch)

        return avg_loss, avg_mpjpe

    def validate(self, epoch):
        self.model.eval()
        err_input = 0
        err_refined = 0
        err_smoothed = 0
        
        with torch.no_grad():
            for i, (input_seq, target_seq) in enumerate(self.val_loader):
                input_seq, target_seq = input_seq.to(self.device), target_seq.to(self.device)
                outputs = self.model(input_seq)
                
                err_input += self.compute_mpjpe(input_seq, target_seq)
                err_refined += self.compute_mpjpe(outputs['refined_seq'], target_seq)
                err_smoothed += self.compute_mpjpe(outputs['smoothed_seq'], target_seq)

                if i == 0:
                    vis_dir = os.path.join(self.config['save_dir'], "vis_results")
                    save_comparison_plot(
                        input_seq[0, 0].cpu().numpy(),
                        target_seq[0, 0].cpu().numpy(),
                        outputs['smoothed_seq'][0, 0].cpu().numpy(),
                        vis_dir, epoch
                    )

        n = len(self.val_loader)
        avg_in = err_input / n
        avg_ref = err_refined / n
        avg_smooth = err_smoothed / n
        
        # TensorBoard: 記錄 Validation 指標
        self.writer.add_scalar('Val/MPJPE_Input', avg_in, epoch)
        self.writer.add_scalar('Val/MPJPE_Refined', avg_ref, epoch)
        self.writer.add_scalar('Val/MPJPE_Final', avg_smooth, epoch)

        return avg_in, avg_ref, avg_smooth

    def fit(self):
        for epoch in range(1, self.config['epochs'] + 1):
            self.logger.info(f"\n=== Epoch {epoch}/{self.config['epochs']} ===")
            
            # Train
            train_loss, train_err = self.train_one_epoch(epoch)
            
            # Validate
            val_in, val_ref, val_smooth = self.validate(epoch)
            
            # Scheduler Step
            self.scheduler.step()
            self.writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Logging
            self.logger.info(f"Train Loss: {train_loss:.4f} | Train MPJPE: {train_err:.2f}")
            self.logger.info(f"Val MPJPE - Input: {val_in:.2f} | Refined: {val_ref:.2f} | Final: {val_smooth:.2f}")
            
            # Save Best
            if val_smooth < self.best_val_err:
                self.best_val_err = val_smooth
                save_path = os.path.join(self.config['save_dir'], "best_model.pth")
                torch.save(self.model.state_dict(), save_path)
                self.logger.info(f"⭐ Best Model Saved! (Err: {self.best_val_err:.2f})")
        
        # 訓練結束關閉 writer
        self.writer.close()