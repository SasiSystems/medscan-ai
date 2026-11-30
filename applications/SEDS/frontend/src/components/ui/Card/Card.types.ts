import { HTMLAttributes, ReactNode } from "react";

export type CardVariant = "default" | "interactive" | "statistic" | "medical" | "ai";

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  variant?: CardVariant;
  header?: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
}
