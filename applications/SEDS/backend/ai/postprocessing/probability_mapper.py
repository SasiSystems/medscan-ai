"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Probability Mapper

Author: Sasidhar A
"""

from typing import Dict, List
import torch
import torch.nn.functional as F


class ProbabilityMapper:
    @staticmethod
    def logits_to_probabilities(logits: torch.Tensor, class_labels: List[str]) -> Dict[str, float]:
        """
        Converts raw model output logits into a calibrated softmax probability distribution dict.
        """
        if logits.ndim > 1:
            logits = logits.squeeze(0)

        probs = F.softmax(logits, dim=0).detach().cpu().numpy()
        return {
            label: float(round(probs[idx], 4))
            for idx, label in enumerate(class_labels)
        }
