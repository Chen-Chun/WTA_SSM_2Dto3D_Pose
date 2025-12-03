import logging
import os
import sys

def setup_logger(save_dir, filename="train.log"):
    """
    設定 Logger，同時輸出到 Console 與 File
    """
    logger = logging.getLogger("ThesisPose")
    logger.setLevel(logging.INFO)
    
    # 避免重複添加 handler
    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    # 1. File Handler (寫入檔案)
    log_file = os.path.join(save_dir, filename)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 2. Stream Handler (輸出到終端機)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger