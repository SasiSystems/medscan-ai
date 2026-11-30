import React, { useState } from "react";
import AppShell from "../components/layout/AppShell/AppShell";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";

export const AIAnalysisStudio: React.FC = () => {
  const [viewMode, setViewMode] = useState<"ORIGINAL" | "GRADCAM" | "SIDE_BY_SIDE">("GRADCAM");
  const [zoomLevel, setZoomLevel] = useState(100);

  const probabilities = [
    { label: "Normal Esophageal Mucosa", prob: 0.018, color: "bg-emerald-500" },
    { label: "Barrett's Esophagus", prob: 0.040, color: "bg-amber-500" },
    { label: "Early ESCC Carcinoma", prob: 0.942, color: "bg-red-600" },
  ];

  return (
    <AppShell
      role="DOCTOR"
      currentPath="/analysis"
      breadcrumbs={[
        { label: "Patients", href: "/patients" },
        { label: "Arthur Pendelton (PAT-2026-0099)", href: "/patients/1" },
        { label: "AI Diagnostic Studio" },
      ]}
    >
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Workspace Action Header */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800 p-4 rounded-xl shadow-sm">
          <div>
            <div className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-indigo-600 animate-pulse"></span>
              <h1 className="font-bold text-lg text-slate-900 dark:text-slate-100">
                AI Diagnostic Analysis Studio
              </h1>
              <Badge variant="ai">EfficientNet-B0 v1.0.0</Badge>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Target Scan ID: <span className="font-mono">SCAN-2026-0099-NBI</span> • Captured: 2026-07-27 09:12 AM
            </p>
          </div>

          <div className="flex items-center gap-2">
            <Button size="sm" variant="outline" onClick={() => setZoomLevel(100)}>
              Reset Zoom ({zoomLevel}%)
            </Button>
            <a href="/reports">
              <Button size="sm" variant="secondary">
                Generate Clinical Report PDF
              </Button>
            </a>
          </div>
        </div>

        {/* 2-Column Split: High-Res Medical Viewer vs AI Findings */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Column: Interactive Image Viewer & Toolbar (7 Cols) */}
          <div className="lg:col-span-7 space-y-4">
            <Card className="p-0 overflow-hidden relative border-indigo-200 dark:border-indigo-950">
              {/* Viewer Mode Selector Toolbar */}
              <div className="p-3 bg-slate-900 text-white flex items-center justify-between border-b border-slate-800">
                <div className="flex items-center gap-1 bg-slate-800 p-1 rounded-lg text-xs font-semibold">
                  <button
                    onClick={() => setViewMode("ORIGINAL")}
                    className={`px-3 py-1 rounded-md transition-colors ${
                      viewMode === "ORIGINAL" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Original
                  </button>
                  <button
                    onClick={() => setViewMode("GRADCAM")}
                    className={`px-3 py-1 rounded-md transition-colors ${
                      viewMode === "GRADCAM" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Grad-CAM Overlay
                  </button>
                  <button
                    onClick={() => setViewMode("SIDE_BY_SIDE")}
                    className={`px-3 py-1 rounded-md transition-colors ${
                      viewMode === "SIDE_BY_SIDE" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Split View
                  </button>
                </div>

                <div className="flex items-center gap-2 text-xs">
                  <button onClick={() => setZoomLevel((z) => Math.min(200, z + 25))} className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700">
                    Zoom +
                  </button>
                  <button onClick={() => setZoomLevel((z) => Math.max(50, z - 25))} className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700">
                    Zoom -
                  </button>
                </div>
              </div>

              {/* Viewport Box */}
              <div className="h-96 bg-slate-950 flex items-center justify-center relative overflow-hidden p-4">
                {viewMode === "SIDE_BY_SIDE" ? (
                  <div className="grid grid-cols-2 gap-2 w-full h-full">
                    <div className="bg-slate-900 rounded-lg flex items-center justify-center text-slate-500 text-xs font-mono border border-slate-800">
                      [ Original Endoscopy Image ]
                    </div>
                    <div className="bg-indigo-950/60 rounded-lg flex items-center justify-center text-indigo-400 text-xs font-mono border border-indigo-900/60">
                      [ Grad-CAM Visual Heatmap ]
                    </div>
                  </div>
                ) : (
                  <div
                    className="transition-all duration-200 flex flex-col items-center justify-center text-center text-slate-300 font-mono text-sm"
                    style={{ transform: `scale(${zoomLevel / 100})` }}
                  >
                    {viewMode === "GRADCAM" ? (
                      <div className="p-8 rounded-xl bg-indigo-950/80 border border-indigo-800 text-indigo-200">
                        <p className="font-bold text-base">🔴 Grad-CAM Feature Heatmap Overlay</p>
                        <p className="text-xs text-indigo-300 mt-2">Focused activation localized on distal esophageal mucosal lesion</p>
                      </div>
                    ) : (
                      <div className="p-8 rounded-xl bg-slate-900 border border-slate-800 text-slate-300">
                        <p className="font-bold text-base">📷 Original HD Endoscopy Image</p>
                        <p className="text-xs text-slate-400 mt-2">640x480 RGB Narrow-Band Imaging (NBI)</p>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </Card>
          </div>

          {/* Right Column: AI Predictions & Probability Distribution (5 Cols) */}
          <div className="lg:col-span-5 space-y-4">
            {/* Primary Finding Card */}
            <Card variant="ai" className="p-5 border-l-4 border-l-red-600">
              <div className="flex items-center justify-between border-b border-indigo-100 dark:border-indigo-950 pb-3">
                <span className="text-xs font-bold uppercase tracking-wider text-red-600 dark:text-red-400">
                  Primary AI Finding
                </span>
                <Badge variant="danger">Risk Level: HIGH</Badge>
              </div>

              <h2 className="text-lg font-bold text-slate-900 dark:text-slate-100 mt-3">
                Early Esophageal Squamous Cell Carcinoma (ESCC)
              </h2>

              <div className="mt-4 space-y-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-700 dark:text-slate-300">Confidence Score</span>
                  <span className="font-bold text-red-600 dark:text-red-400 text-base">94.2%</span>
                </div>
                <div className="w-full bg-slate-200 dark:bg-zinc-800 h-3 rounded-full overflow-hidden">
                  <div className="bg-red-600 h-3 rounded-full" style={{ width: "94.2%" }}></div>
                </div>
              </div>

              {/* Clinical Narrative */}
              <div className="mt-4 p-3.5 rounded-lg bg-slate-50 dark:bg-zinc-900 border border-slate-200/80 dark:border-zinc-800 text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                <span className="font-bold text-slate-900 dark:text-slate-100 block mb-1">
                  AI Visual Diagnostic Summary:
                </span>
                Visual features indicate localized mucosal irregularity, abnormal microvascular pattern, and elevated risk of early-stage esophageal squamous cell carcinoma.
              </div>
            </Card>

            {/* Calibrated Class Probability Distribution */}
            <Card className="p-5">
              <h4 className="font-bold text-xs uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-4">
                Calibrated Class Probability Distribution
              </h4>

              <div className="space-y-3">
                {probabilities.map((item, idx) => (
                  <div key={idx}>
                    <div className="flex items-center justify-between text-xs text-slate-700 dark:text-slate-300 mb-1">
                      <span>{item.label}</span>
                      <span className="font-mono font-bold">{(item.prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-slate-100 dark:bg-zinc-800 h-2 rounded-full overflow-hidden">
                      <div className={`${item.color} h-2 rounded-full`} style={{ width: `${item.prob * 100}%` }}></div>
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          </div>
        </div>
      </div>
    </AppShell>
  );
};

export default AIAnalysisStudio;
