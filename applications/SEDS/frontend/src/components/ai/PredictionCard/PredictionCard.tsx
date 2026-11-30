import React from "react";
import { Badge } from "../../ui/Badge";
import { Button } from "../../ui/Button";
import { Card } from "../../ui/Card";
import { PredictionCardProps } from "./PredictionCard.types";

export const PredictionCard: React.FC<PredictionCardProps> = ({
  predictionClass,
  confidence,
  riskLevel,
  modelName,
  modelVersion,
  inferenceTimeMs,
  explanation,
  gradcamPath,
  onGenerateReport,
  className = "",
}) => {
  const confidencePercent = (confidence * 100).toFixed(1);

  const riskBadgeVariant = {
    LOW: "success" as const,
    MEDIUM: "warning" as const,
    HIGH: "danger" as const,
    CRITICAL: "danger" as const,
  }[riskLevel];

  return (
    <Card variant="ai" className={`border-l-4 border-l-indigo-600 ${className}`}>
      <div className="flex flex-col gap-4">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-indigo-100 dark:border-indigo-950 pb-3">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-indigo-600 animate-pulse"></span>
            <span className="text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-indigo-400">
              AI Diagnostic Inference
            </span>
          </div>
          <Badge variant={riskBadgeVariant}>Risk Level: {riskLevel}</Badge>
        </div>

        {/* Prediction Class Title & Confidence */}
        <div>
          <h3 className="text-xl font-bold text-slate-900 dark:text-slate-100">
            {predictionClass}
          </h3>
          <div className="mt-2 flex items-center gap-3">
            <div className="w-full bg-slate-200 dark:bg-zinc-800 rounded-full h-2.5 overflow-hidden">
              <div
                className="bg-indigo-600 h-2.5 rounded-full transition-all duration-500"
                style={{ width: `${confidencePercent}%` }}
              ></div>
            </div>
            <span className="text-sm font-bold text-indigo-600 dark:text-indigo-400 shrink-0">
              {confidencePercent}%
            </span>
          </div>
        </div>

        {/* Clinical Explanation */}
        {explanation && (
          <div className="p-3.5 rounded-lg bg-slate-50 dark:bg-zinc-900 border border-slate-200/80 dark:border-zinc-800 text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
            <span className="font-semibold text-slate-900 dark:text-slate-100 block mb-1">
              Diagnostic Narrative:
            </span>
            {explanation}
          </div>
        )}

        {/* Metadata Footer */}
        <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 border-t border-slate-100 dark:border-zinc-800/80 pt-3">
          <div>
            <span>Model: {modelName} ({modelVersion})</span>
            <span className="mx-2">•</span>
            <span>Latency: {inferenceTimeMs} ms</span>
          </div>
          {onGenerateReport && (
            <Button size="sm" variant="secondary" onClick={onGenerateReport}>
              Generate Report
            </Button>
          )}
        </div>
      </div>
    </Card>
  );
};

export default PredictionCard;
