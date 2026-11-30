import React from "react";

export interface WelcomeHeaderProps {
  doctorName?: string;
  scheduledCount?: number;
  pendingReviewCount?: number;
}

export const WelcomeHeader: React.FC<WelcomeHeaderProps> = ({
  doctorName = "Dr. Sarah Wilson",
  scheduledCount = 24,
  pendingReviewCount = 6,
}) => {
  const currentDateStr = new Date().toLocaleDateString("en-US", {
    weekday: "long",
    year: "numeric",
    month: "long",
    day: "numeric",
  });

  return (
    <div className="flex flex-col md:flex-row md:items-center justify-between pb-6 border-b border-slate-200 dark:border-zinc-800 gap-4">
      <div>
        <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100 tracking-tight">
          Good Morning, {doctorName} 👋
        </h1>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          {currentDateStr} • <span className="font-semibold text-slate-700 dark:text-slate-300">{scheduledCount} Patients</span> Scheduled Today
        </p>
      </div>

      <div className="flex items-center gap-3">
        <a
          href="/patients"
          className="px-4 py-2 text-xs font-semibold rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white shadow-sm transition-all flex items-center gap-2"
        >
          <span>Resume Reviews</span>
          {pendingReviewCount > 0 && (
            <span className="px-1.5 py-0.5 rounded-full bg-white/20 text-[10px] font-bold">
              {pendingReviewCount}
            </span>
          )}
        </a>
      </div>
    </div>
  );
};

export default WelcomeHeader;
