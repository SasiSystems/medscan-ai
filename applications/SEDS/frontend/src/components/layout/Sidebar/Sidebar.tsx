import React, { useState } from "react";
import SidebarItem from "./SidebarItem";

export type UserRole = "DOCTOR" | "ADMIN" | "AI_OPS";

export interface SidebarProps {
  role?: UserRole;
  currentPath?: string;
  userName?: string;
  userTitle?: string;
}

export const Sidebar: React.FC<SidebarProps> = ({
  role = "DOCTOR",
  currentPath = "/dashboard",
  userName = "Dr. Sarah Wilson",
  userTitle = "Consultant Gastroenterologist",
}) => {
  const [isCollapsed, setIsCollapsed] = useState(false);

  const navItems = {
    DOCTOR: [
      { label: "Dashboard", href: "/dashboard", icon: "🏥", badge: undefined },
      { label: "Patient Queue", href: "/patients", icon: "👤", badge: 6 },
      { label: "Scan Upload", href: "/scans/upload", icon: "📷", badge: undefined },
      { label: "AI Analysis Studio", href: "/analysis", icon: "🧠", badge: 2 },
      { label: "Reports Center", href: "/reports", icon: "📄", badge: undefined },
      { label: "Analytics", href: "/analytics", icon: "📈", badge: undefined },
      { label: "Settings", href: "/settings", icon: "⚙", badge: undefined },
    ],
    ADMIN: [
      { label: "Admin Dashboard", href: "/admin", icon: "📊" },
      { label: "User Management", href: "/admin/users", icon: "👥" },
      { label: "Departments", href: "/admin/departments", icon: "🏢" },
      { label: "AI Models Registry", href: "/admin/models", icon: "🤖" },
      { label: "Audit Center", href: "/admin/audit", icon: "📋" },
      { label: "Settings", href: "/settings", icon: "⚙" },
    ],
    AI_OPS: [
      { label: "Operations Dashboard", href: "/ops", icon: "⚡" },
      { label: "Model Registry", href: "/ops/models", icon: "🧠" },
      { label: "System Health", href: "/ops/health", icon: "💚" },
      { label: "Inference Latency", href: "/ops/latency", icon: "⏱" },
      { label: "Logs", href: "/ops/logs", icon: "📜" },
    ],
  }[role];

  return (
    <aside
      className={`h-screen bg-white dark:bg-zinc-900 border-r border-slate-200 dark:border-zinc-800 flex flex-col transition-all duration-200 select-none ${
        isCollapsed ? "w-16" : "w-64"
      }`}
    >
      {/* Brand Header */}
      <div className="h-16 px-4 flex items-center justify-between border-b border-slate-100 dark:border-zinc-800">
        {!isCollapsed && (
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-bold text-base shadow-sm">
              M
            </div>
            <div>
              <h1 className="font-bold text-sm text-slate-900 dark:text-slate-100 leading-none">
                MedScan AI
              </h1>
              <span className="text-[10px] text-indigo-600 dark:text-indigo-400 font-semibold tracking-wider uppercase">
                SEDS Platform
              </span>
            </div>
          </div>
        )}
        <button
          onClick={() => setIsCollapsed(!isCollapsed)}
          className="p-1.5 rounded-md text-slate-400 hover:bg-slate-100 dark:hover:bg-zinc-800 transition-colors"
          title={isCollapsed ? "Expand Sidebar" : "Collapse Sidebar"}
        >
          {isCollapsed ? "➔" : "⬅"}
        </button>
      </div>

      {/* Navigation Menu */}
      <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
        {navItems.map((item) => (
          <SidebarItem
            key={item.href}
            icon={item.icon}
            label={item.label}
            href={item.href}
            isActive={currentPath === item.href}
            isCollapsed={isCollapsed}
            badgeCount={item.badge}
          />
        ))}
      </nav>

      {/* User Profile Footer */}
      <div className="p-3 border-t border-slate-100 dark:border-zinc-800 flex items-center gap-3">
        <div className="h-9 w-9 rounded-full bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 font-bold flex items-center justify-center text-xs shrink-0">
          SW
        </div>
        {!isCollapsed && (
          <div className="truncate">
            <p className="text-xs font-semibold text-slate-900 dark:text-slate-100 truncate">
              {userName}
            </p>
            <p className="text-[10px] text-slate-500 dark:text-slate-400 truncate">
              {userTitle}
            </p>
          </div>
        )}
      </div>
    </aside>
  );
};

export default Sidebar;
