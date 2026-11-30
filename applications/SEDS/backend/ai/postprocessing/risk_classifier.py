"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Clinical Risk Classifier & Threshold Manager

Author: Sasidhar A
"""

from typing import Dict, Tuple
from backend.ai.config import ai_config
from backend.models.prediction import RiskLevel


class RiskClassifier:
    @staticmethod
    def classify_risk_and_recommendation(
        predicted_class: str, confidence: float, probabilities: Dict[str, float]
    ) -> Tuple[RiskLevel, str]:
        """
        Determines clinical risk category (LOW, MEDIUM, HIGH) and generates AI recommendation narrative based on confidence thresholds.
        """
        is_malignant = "Carcinoma" in predicted_class or "ESCC" in predicted_class or "Severe" in predicted_class
        is_precancerous = "Barrett" in predicted_class or "Dysplasia" in predicted_class

        if is_malignant:
            if confidence >= ai_config.HIGH_CONFIDENCE_THRESHOLD:
                risk_level = RiskLevel.HIGH
                recommendation = (
                    "CRITICAL: High confidence AI detection of malignant lesion. "
                    "Immediate chromoendoscopy guided target biopsy and urgent gastroenterology consultation recommended."
                )
            else:
                risk_level = RiskLevel.HIGH
                recommendation = (
                    "HIGH RISK: Suspected esophageal lesion detected. "
                    "Recommend follow-up high-definition endoscopy and specialist review."
                )
        elif is_precancerous:
            if confidence >= ai_config.MEDIUM_CONFIDENCE_THRESHOLD:
                risk_level = RiskLevel.MEDIUM
                recommendation = (
                    "MODERATE RISK: Features consistent with Barrett's Esophagus / Precancerous dysplasia. "
                    "Recommend endoscopic surveillance within 3 to 6 months."
                )
            else:
                risk_level = RiskLevel.MEDIUM
                recommendation = (
                    "MODERATE RISK: Low-confidence mucosal change detected. "
                    "Manual clinical correlation recommended."
                )
        else:
            if confidence >= ai_config.HIGH_CONFIDENCE_THRESHOLD:
                risk_level = RiskLevel.LOW
                recommendation = (
                    "LOW RISK: Normal esophageal mucosal architecture. "
                    "Standard routine follow-up as clinically indicated."
                )
            else:
                risk_level = RiskLevel.LOW
                recommendation = (
                    "LOW RISK: Inconclusive findings. "
                    "Recommend repeat scan if clinical symptoms persist."
                )

        return risk_level, recommendation
