import React from "react";
import { CardProps } from "./Card.types";

export const Card: React.FC<CardProps> = ({
  variant = "default",
  header,
  footer,
  children,
  className = "",
  ...props
}) => {
  const baseStyles =
    "rounded-xl bg-white border border-slate-200 shadow-sm overflow-hidden dark:bg-zinc-900 dark:border-zinc-800 transition-all";

  const variantStyles = {
    default: "",
    interactive:
      "hover:shadow-md hover:border-slate-300 dark:hover:border-zinc-700 cursor-pointer",
    statistic: "p-5 border-l-4 border-l-blue-600 dark:border-l-blue-500",
    medical: "border-emerald-200 dark:border-emerald-950 bg-emerald-50/20 dark:bg-emerald-950/10",
    ai: "border-indigo-200 dark:border-indigo-950 bg-indigo-50/20 dark:bg-indigo-950/10 shadow-indigo-100 dark:shadow-none",
  };

  return (
    <div
      className={`${baseStyles} ${variantStyles[variant]} ${className}`}
      {...props}
    >
      {header && (
        <div className="px-6 py-4 border-b border-slate-100 dark:border-zinc-800/80 font-semibold text-slate-900 dark:text-slate-100">
          {header}
        </div>
      )}
      <div className="p-6">{children}</div>
      {footer && (
        <div className="px-6 py-3 bg-slate-50/80 dark:bg-zinc-900/80 border-t border-slate-100 dark:border-zinc-800 text-xs text-slate-500 dark:text-slate-400">
          {footer}
        </div>
      )}
    </div>
  );
};

export default Card;
