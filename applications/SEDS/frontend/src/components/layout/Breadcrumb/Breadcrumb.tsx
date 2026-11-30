import React from "react";

export interface BreadcrumbItem {
  label: string;
  href?: string;
}

export interface BreadcrumbProps {
  items: BreadcrumbItem[];
}

export const Breadcrumb: React.FC<BreadcrumbProps> = ({ items }) => {
  return (
    <nav className="flex items-center text-xs text-slate-500 dark:text-slate-400 select-none">
      {items.map((item, index) => {
        const isLast = index === items.length - 1;
        return (
          <React.Fragment key={index}>
            {index > 0 && <span className="mx-2 text-slate-300 dark:text-slate-600">/</span>}
            {isLast || !item.href ? (
              <span className={`font-medium ${isLast ? "text-slate-900 dark:text-slate-100" : ""}`}>
                {item.label}
              </span>
            ) : (
              <a href={item.href} className="hover:text-slate-800 dark:hover:text-slate-200 transition-colors">
                {item.label}
              </a>
            )}
          </React.Fragment>
        );
      })}
    </nav>
  );
};

export default Breadcrumb;
