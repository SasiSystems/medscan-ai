import React from "react";
import { Badge } from "../components/ui/Badge";

export interface TimelineEvent {
  id: string;
  title: string;
  timestamp: string;
  actor: string;
  description: string;
  status: "COMPLETED" | "IN_PROGRESS" | "PENDING";
  category: "CLINICAL" | "AI" | "REPORT";
}

export interface ClinicalTimelineProps {
  events?: TimelineEvent[];
}

export const ClinicalTimeline: React.FC<ClinicalTimelineProps> = ({ events }) => {
  const defaultEvents: TimelineEvent[] = [
    {
      id: "ev-1",
      title: "Patient Registered",
      timestamp: "Today, 08:30 AM",
      actor: "Reception / Intake",
      description: "Arthur Pendelton (PAT-2026-0099) registered for gastroenterology evaluation.",
      status: "COMPLETED",
      category: "CLINICAL",
    },
    {
      id: "ev-2",
      title: "Endoscopic Scan Uploaded",
      timestamp: "Today, 09:12 AM",
      actor: "Nurse David Miller",
      description: "High-definition narrow-band imaging scan uploaded for distal esophageal region.",
      status: "COMPLETED",
      category: "CLINICAL",
    },
    {
      id: "ev-3",
      title: "AI Inference & Grad-CAM Heatmap Generated",
      timestamp: "Today, 09:13 AM",
      actor: "SEDS EfficientNet Engine v1.0",
      description: "Primary finding: Early Esophageal Squamous Cell Carcinoma (ESCC) with 94.2% confidence.",
      status: "COMPLETED",
      category: "AI",
    },
    {
      id: "ev-4",
      title: "Diagnostic Report Generated & Awaiting Doctor Signature",
      timestamp: "Today, 09:20 AM",
      actor: "Dr. Sarah Wilson",
      description: "Draft report prepared with AI diagnostic narrative & recommended targeted biopsy.",
      status: "IN_PROGRESS",
      category: "REPORT",
    },
  ];

  const list = events || defaultEvents;

  return (
    <div className="bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800 rounded-xl p-6 shadow-sm">
      <h3 className="font-bold text-sm text-slate-900 dark:text-slate-100 mb-6">
        Patient Clinical Activity Timeline
      </h3>

      <div className="relative border-l-2 border-slate-200 dark:border-zinc-800 ml-3 space-y-6">
        {list.map((event) => (
          <div key={event.id} className="relative pl-6">
            {/* Timeline Dot */}
            <span
              className={`absolute -left-[9px] top-1 h-4 w-4 rounded-full border-2 border-white dark:border-zinc-900 ${
                event.status === "COMPLETED"
                  ? "bg-emerald-500"
                  : event.status === "IN_PROGRESS"
                  ? "bg-indigo-600 animate-pulse"
                  : "bg-slate-300"
              }`}
            ></span>

            <div className="flex items-center justify-between gap-2">
              <h4 className="text-xs font-bold text-slate-900 dark:text-slate-100">
                {event.title}
              </h4>
              <Badge variant={event.category === "AI" ? "ai" : event.category === "REPORT" ? "secondary" : "clinical"}>
                {event.category}
              </Badge>
            </div>

            <p className="text-xs text-slate-600 dark:text-slate-300 mt-1 leading-relaxed">
              {event.description}
            </p>

            <div className="mt-2 flex items-center gap-3 text-[11px] text-slate-400">
              <span>⏰ {event.timestamp}</span>
              <span>•</span>
              <span>👤 {event.actor}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

export default ClinicalTimeline;
