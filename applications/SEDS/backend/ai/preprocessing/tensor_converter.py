"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Tensor Batch & Device Converter

Author: Sasidhar A
"""

import torch
from backend.ai.config import ai_config


class TensorConverter:
    @staticmethod
    def prepare_batch_tensor(
        tensor: torch.Tensor, device: str = ai_config.DEVICE
    ) -> torch.Tensor:
        """
        Adds batch dimension (1, C, H, W) and casts to torch.float32 on target hardware device.
        """
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        target_device = torch.device(device if torch.cuda.is_available() and device.lower() == "cuda" else "cpu")
        return tensor.to(device=target_device, dtype=torch.float32)
