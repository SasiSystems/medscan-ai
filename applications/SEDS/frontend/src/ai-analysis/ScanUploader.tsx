import React, { useState } from "react";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";

export interface ScanUploaderProps {
  patientId?: string;
  onUploadSuccess?: (scanId: string) => void;
}

export const ScanUploader: React.FC<ScanUploaderProps> = ({
  patientId = "PAT-2026-0099",
  onUploadSuccess,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [processingStage, setProcessingStage] = useState<string>("IDLE");

  const handleFileDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
    }
  };

  const handleStartUploadAndInference = () => {
    if (!selectedFile) return;

    setIsUploading(true);
    setUploadProgress(25);
    setProcessingStage("UPLOADING");

    setTimeout(() => {
      setUploadProgress(50);
      setProcessingStage("PREPROCESSING");
    }, 800);

    setTimeout(() => {
      setUploadProgress(75);
      setProcessingStage("INFERENCE");
    }, 1600);

    setTimeout(() => {
      setUploadProgress(100);
      setProcessingStage("COMPLETED");
      setIsUploading(false);
      if (onUploadSuccess) onUploadSuccess("SCAN-UUID-88992");
    }, 2400);
  };

  return (
    <Card className="max-w-2xl mx-auto p-6">
      <div className="border-b border-slate-100 dark:border-zinc-800 pb-4 mb-6">
        <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">
          Upload Endoscopic Scan for AI Diagnosis
        </h3>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Target Patient ID: <span className="font-mono font-semibold text-slate-700 dark:text-slate-300">{patientId}</span>
        </p>
      </div>

      {/* Drag & Drop Zone */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleFileDrop}
        className="border-2 border-dashed border-indigo-200 dark:border-indigo-950 hover:border-indigo-500 dark:hover:border-indigo-500 bg-indigo-50/20 dark:bg-indigo-950/10 rounded-xl p-8 text-center transition-all cursor-pointer"
      >
        <div className="flex flex-col items-center gap-3">
          <div className="h-12 w-12 rounded-full bg-indigo-100 dark:bg-indigo-950 text-indigo-600 dark:text-indigo-400 flex items-center justify-center text-2xl">
            📷
          </div>
          <div>
            <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Drag & Drop Endoscopy Scan Image
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Supports JPEG, PNG, TIFF, BMP up to 50 MB
            </p>
          </div>

          <label className="mt-2 inline-flex items-center px-4 py-2 rounded-lg bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 text-xs font-semibold hover:bg-slate-800 transition-colors cursor-pointer">
            <span>Browse Files</span>
            <input type="file" accept="image/*" onChange={handleFileSelect} className="hidden" />
          </label>
        </div>
      </div>

      {/* Selected File Details */}
      {selectedFile && (
        <div className="mt-6 p-4 rounded-xl bg-slate-50 dark:bg-zinc-800/60 border border-slate-200 dark:border-zinc-800 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-2xl">🖼️</span>
            <div>
              <p className="text-xs font-bold text-slate-900 dark:text-slate-100">{selectedFile.name}</p>
              <p className="text-[11px] text-slate-500">{(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</p>
            </div>
          </div>

          <Button
            size="sm"
            variant="secondary"
            isLoading={isUploading}
            onClick={handleStartUploadAndInference}
          >
            Run AI Diagnosis
          </Button>
        </div>
      )}

      {/* Pipeline Status Indicator */}
      {isUploading || processingStage === "COMPLETED" ? (
        <div className="mt-6 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
            <span>Pipeline Status: <strong className="text-indigo-600 dark:text-indigo-400">{processingStage}</strong></span>
            <span>{uploadProgress}%</span>
          </div>
          <div className="w-full bg-slate-200 dark:bg-zinc-800 h-2 rounded-full overflow-hidden">
            <div className="bg-indigo-600 h-2 rounded-full transition-all duration-300" style={{ width: `${uploadProgress}%` }}></div>
          </div>
        </div>
      ) : null}
    </Card>
  );
};

export default ScanUploader;
