# WTA_SSM_2Dto3D_Pose

Winner-Takes-All Autoencoder Integrated with State Space Modeling for Stable 2D-to-3D Human Pose Transformation.

本專案實作了一個結合 **Winner-Takes-All Autoencoder (WTA-AE)** 與 **State Space Model (SSM)** 的
2D-to-3D 人體骨架重建模型，針對影片序列進行穩定的 3D skeleton 時間序列預測。

---

## 1. 環境設定 (conda)

本專案在以下環境測試通過：

- Python 3.8.20  
- PyTorch 1.7.1 (`+cu110`，對應 CUDA 11.0)  
- torchvision 0.8.2  
- torchaudio 0.7.2  

其他常用套件（節錄）：

- numpy 1.23.5  
- scipy 1.10.1  
- scikit-learn 1.3.2  
- matplotlib 3.7.3  
- mmpose 1.3.2  

> 你可以直接使用 `requirements.txt` 來安裝完整依賴。

### 1.1 建立 conda 環境

```bash
# 建立環境
conda create -n 3dhp python=3.8 -y
conda activate 3dhp

# 安裝套件
pip install -r requirements.txt
