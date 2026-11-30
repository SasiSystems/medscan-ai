import React from "react";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";

export interface PatientQueueItem {
  id: string;
  name: string;
  age: number;
  gender: string;
  caseId: string;
  priority: "HIGH" | "MEDIUM" | "LOW";
  status: "REVIEW_REQUIRED" | "AI_PROCESSING" | "COMPLETED";
  aiClass: string;
  confidence: number;
}

export const PatientQueueWidget: React.FC = () => {
  const queueItems: PatientQueueItem[] = [
    {
      id: "P-101",
      name: "Arthur Pendelton",
      age: 51,
      gender: "Male",
      caseId: "PAT-2026-0099",
      priority: "HIGH",
      status: "REVIEW_REQUIRED",
      aiClass: "Early Esophageal Squamous Cell Carcinoma (ESCC)",
      confidence: 0.942,
    },
    {
      id: "P-102",
      name: "Elena Rostova",
      age: 44,
      gender: "Female",
      caseId: "PAT-2026-0104",
      priority: "MEDIUM",
      status: "REVIEW_REQUIRED",
      aiClass: "Barrett's Esophagus with Low-Grade Dysplasia",
      confidence: 0.885,
    },
    {
      id: "P-103",
      name: "Marcus Vance",
      age: 62,
      gender: "Male",
      caseId: "PAT-2026-0082",
      priority: "LOW",
      status: "COMPLETED",
      aiClass: "Normal Esophageal Mucosa",
      confidence: 0.991,
    },
  ];

  return (
    <div className="bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800 rounded-xl overflow-hidden shadow-sm">
      <div className="p-4 border-b border-slate-100 dark:border-zinc-800 flex items-center justify-between">
        <div>
          <h3 className="font-semibold text-sm text-slate-900 dark:text-slate-100">
            Today's Priority Patient Queue
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Cases awaiting diagnostic confirmation & report generation
          </p>
        </div>
        <a href="/patients" className="text-xs font-semibold text-indigo-600 dark:text-indigo-400 hover:underline">
          View All Queue →
        </a>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="bg-slate-50 dark:bg-zinc-800/50 border-b border-slate-100 dark:border-zinc-800 text-slate-500 dark:text-slate-400 uppercase font-semibold text-[10px]">
              <th className="py-3 px-4">Priority</th>
              <th className="py-3 px-4">Patient</th>
              <th className="py-3 px-4">Case ID</th>
              <th className="py-3 px-4">AI Diagnostic Prediction</th>
              <th className="py-3 px-4">Confidence</th>
              <th className="py-3 px-4 text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-zinc-800/80">
            {queueItems.map((item) => (
              <tr key={item.id} className="hover:bg-slate-50/80 dark:hover:bg-zinc-800/40 transition-colors">
                <td className="py-3 px-4">
                  <Badge variant={item.priority === "HIGH" ? "danger" : item.priority === "MEDIUM" ? "warning" : "success"}>
                    {item.priority}
                  </Badge>
                </td>
                <td className="py-3 px-4 font-semibold text-slate-900 dark:text-slate-100">
                  {item.name} <span className="text-slate-400 font-normal">({item.age}y, {item.gender})</span>
                </td>
                <td className="py-3 px-4 text-slate-500 font-mono">{item.caseId}</td>
                <td className="py-3 px-4 font-medium text-slate-800 dark:text-slate-200">
                  {item.aiClass}
                </td>
                <td className="py-3 px-4 font-bold text-indigo-600 dark:text-indigo-400">
                  {(item.confidence * 100).toFixed(1)}%
                </td>
                <td className="py-3 px-4 text-right">
                  <Button size="sm" variant={item.status === "COMPLETED" ? "outline" : "secondary"}>
                    {item.status === "COMPLETED" ? "View Report" : "Review Case"}
                  </Button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default PatientQueueWidget;
