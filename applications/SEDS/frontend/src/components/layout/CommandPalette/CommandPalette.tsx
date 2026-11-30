import React, { useEffect, useState } from "react";

export interface CommandPaletteProps {
  isOpen: boolean;
  onClose: () => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({ isOpen, onClose }) => {
  const [query, setQuery] = useState("");

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (isOpen) onClose();
        else setQuery("");
      }
      if (e.key === "Escape" && isOpen) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const commands = [
    { category: "Clinical", title: "Open Patient Queue", icon: "👤", action: "/patients" },
    { category: "Clinical", title: "Upload Endoscopy Scan", icon: "📷", action: "/scans/upload" },
    { category: "AI Engine", title: "Open AI Analysis Studio", icon: "🧠", action: "/analysis" },
    { category: "Reports", title: "Generate Clinical PDF Report", icon: "📄", action: "/reports" },
    { category: "System", title: "Check System Health Status", icon: "💚", action: "/health" },
  ];

  const filteredCommands = commands.filter((cmd) =>
    cmd.title.toLowerCase().includes(query.toLowerCase())
  );

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-xs flex items-start justify-center pt-20 px-4">
      <div className="w-full max-w-lg bg-white dark:bg-zinc-900 rounded-xl shadow-2xl border border-slate-200 dark:border-zinc-800 overflow-hidden">
        {/* Search Input */}
        <div className="p-4 border-b border-slate-100 dark:border-zinc-800 flex items-center gap-3">
          <span className="text-slate-400">🔍</span>
          <input
            type="text"
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Type a command or search patient..."
            className="w-full text-sm bg-transparent text-slate-900 dark:text-slate-100 focus:outline-none placeholder-slate-400"
          />
          <kbd className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-zinc-800 text-[10px] text-slate-500">
            ESC
          </kbd>
        </div>

        {/* Action Results */}
        <div className="max-h-72 overflow-y-auto p-2">
          {filteredCommands.length > 0 ? (
            filteredCommands.map((cmd, idx) => (
              <a
                key={idx}
                href={cmd.action}
                onClick={onClose}
                className="flex items-center justify-between p-3 rounded-lg hover:bg-slate-100 dark:hover:bg-zinc-800/80 transition-colors text-sm text-slate-700 dark:text-slate-200 cursor-pointer"
              >
                <div className="flex items-center gap-3">
                  <span>{cmd.icon}</span>
                  <span className="font-medium">{cmd.title}</span>
                </div>
                <span className="text-[10px] uppercase font-semibold text-slate-400">
                  {cmd.category}
                </span>
              </a>
            ))
          ) : (
            <div className="p-6 text-center text-xs text-slate-400">
              No matching commands found for "{query}"
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default CommandPalette;
