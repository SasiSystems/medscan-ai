import React from "react";
import { Card } from "../components/ui/Card";

export interface StatItem {
  title: string;
  value: string | number;
  subtitle: string;
  icon: string;
  variant: "default" | "statistic" | "medical" | "ai";
}

export const StatsGrid: React.FC = () => {
  const stats: StatItem[] = [
    {
      title: "Patients Today",
      value: 24,
      subtitle: "+4 from yesterday",
      icon: "👤",
      variant: "statistic",
    },
    {
      title: "Pending AI Reviews",
      value: 6,
      subtitle: "Requires doctor confirmation",
      icon: "🧠",
      variant: "ai",
    },
    {
      title: "Critical Cases",
      value: 2,
      subtitle: "High confidence ESCC lesions",
      icon: "🚨",
      variant: "medical",
    },
    {
      title: "Reports Completed",
      value: 18,
      subtitle: "Signed & archived",
      icon: "📄",
      variant: "default",
    },
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 my-6">
      {stats.map((stat, idx) => (
        <Card key={idx} variant={stat.variant} className="p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              {stat.title}
            </span>
            <span className="text-xl">{stat.icon}</span>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-slate-900 dark:text-slate-100">
              {stat.value}
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
            {stat.subtitle}
          </p>
        </Card>
      ))}
    </div>
  );
};

export default StatsGrid;
