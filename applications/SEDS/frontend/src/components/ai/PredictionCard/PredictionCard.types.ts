import { ReactNode } from "react";

export interface PredictionCardProps {
  predictionClass: string;
  confidence: number;
  riskLevel: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  modelName: string;
  modelVersion: string;
  inferenceTimeMs: number;
  explanation?: string;
  gradcamPath?: string;
  onGenerateReport?: () => void;
  className?: string;
}
