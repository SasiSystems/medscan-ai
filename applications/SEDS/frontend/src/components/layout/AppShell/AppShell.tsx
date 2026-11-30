import React, { ReactNode, useState } from "react";
import CommandPalette from "../CommandPalette/CommandPalette";
import Header from "../Header/Header";
import Sidebar, { UserRole } from "../Sidebar/Sidebar";

export interface AppShellProps {
  role?: UserRole;
  currentPath?: string;
  breadcrumbs?: Array<{ label: string; href?: string }>;
  children: ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({
  role = "DOCTOR",
  currentPath = "/dashboard",
  breadcrumbs,
  children,
}) => {
  const [isCommandPaletteOpen, setIsCommandPaletteOpen] = useState(false);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-50 dark:bg-zinc-950 font-sans antialiased text-slate-900 dark:text-slate-100">
      {/* Role-Aware Sidebar */}
      <Sidebar role={role} currentPath={currentPath} />

      {/* Main Workspace Area */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        {/* Global Header */}
        <Header
          breadcrumbs={breadcrumbs}
          onOpenCommandPalette={() => setIsCommandPaletteOpen(true)}
        />

        {/* Scrollable Page Content */}
        <main className="flex-1 overflow-y-auto p-6">{children}</main>
      </div>

      {/* Global Command Palette Modal (Ctrl+K) */}
      <CommandPalette
        isOpen={isCommandPaletteOpen}
        onClose={() => setIsCommandPaletteOpen(false)}
      />
    </div>
  );
};

export default AppShell;
