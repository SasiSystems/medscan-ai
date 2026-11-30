import React from "react";
import Breadcrumb, { BreadcrumbItem } from "../Breadcrumb/Breadcrumb";

export interface HeaderProps {
  breadcrumbs?: BreadcrumbItem[];
  onOpenCommandPalette?: () => void;
  unreadNotifications?: number;
}

export const Header: React.FC<HeaderProps> = ({
  breadcrumbs = [{ label: "Dashboard", href: "/dashboard" }],
  onOpenCommandPalette,
  unreadNotifications = 3,
}) => {
  return (
    <header className="h-16 bg-white dark:bg-zinc-900 border-b border-slate-200 dark:border-zinc-800 px-6 flex items-center justify-between select-none">
      {/* Left: Breadcrumbs */}
      <Breadcrumb items={breadcrumbs} />

      {/* Right Actions: Command Palette Trigger, Notifications & Profile */}
      <div className="flex items-center gap-3">
        {/* Command Palette Trigger (Ctrl+K) */}
        <button
          onClick={onOpenCommandPalette}
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg border border-slate-200 dark:border-zinc-800 text-xs text-slate-500 dark:text-slate-400 bg-slate-50 dark:bg-zinc-800/50 hover:bg-slate-100 dark:hover:bg-zinc-800 transition-colors"
        >
          <span>🔍</span>
          <span>Search or command...</span>
          <kbd className="px-1.5 py-0.5 rounded bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-700 text-[10px] font-mono text-slate-500">
            Ctrl K
          </kbd>
        </button>

        {/* Notifications Button */}
        <button className="relative p-2 rounded-lg text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-zinc-800 transition-colors">
          <span>🔔</span>
          {unreadNotifications > 0 && (
            <span className="absolute top-1 right-1 h-2 w-2 rounded-full bg-red-500 ring-2 ring-white dark:ring-zinc-900"></span>
          )}
        </button>

        {/* Health Status Indicator */}
        <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-200/60 dark:border-emerald-900/60 text-[11px] font-medium text-emerald-700 dark:text-emerald-400">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
          <span>System Ready</span>
        </div>
      </div>
    </header>
  );
};

export default Header;
