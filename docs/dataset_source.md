# Dataset and Preprocessing Details

This project uses and extends the dataset processing pipeline from  
[Uplift-Upsample-3DHPE](https://github.com/goldbricklemon/uplift-upsample-3dhpe).

## 1. Base Dataset
The original dataset provides paired 2D and 3D human keypoints
for training 2D-to-3D human pose estimation models.

## 2. Adaptations in This Work
- Converted `.npz` keypoints into unified temporal sequences.
- Added sequence slicing for multi-frame learning (5 frames per sample).
- Implemented WTA-based frame selection before encoding.
- Added bone-length loss and SSM for temporal stability.

## 3. Usage
Please follow the instructions in the original repository to
generate or download the base dataset, then place the processed
data under:

