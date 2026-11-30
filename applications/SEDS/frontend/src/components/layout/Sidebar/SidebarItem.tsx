import React, { ReactNode } from "react";

export interface SidebarItemProps {
  icon: ReactNode;
  label: string;
  href: string;
  isActive?: boolean;
  isCollapsed?: boolean;
  badgeCount?: number;
  onClick?: () => void;
}

export const SidebarItem: React.FC<SidebarItemProps> = ({
  icon,
  label,
  href,
  isActive = false,
  isCollapsed = false,
  badgeCount,
  onClick,
}) => {
  return (
    <a
      href={href}
      onClick={onClick}
      className={`group relative flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-150 select-none ${
        isActive
          ? "bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 shadow-sm"
          : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-zinc-800/80 dark:hover:text-slate-100"
      }`}
      title={isCollapsed ? label : undefined}
    >
      <span className="shrink-0 text-base">{icon}</span>
      {!isCollapsed && <span className="truncate">{label}</span>}
      {!isCollapsed && badgeCount !== undefined && badgeCount > 0 && (
        <span
          className={`ml-auto px-2 py-0.5 rounded-full text-[10px] font-bold ${
            isActive
              ? "bg-blue-500 text-white"
              : "bg-slate-200 text-slate-700 dark:bg-zinc-800 dark:text-slate-300"
          }`}
        >
          {badgeCount}
        </span>
      )}
    </a>
  );
};

export default SidebarItem;
