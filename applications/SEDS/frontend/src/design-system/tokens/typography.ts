/**
 * MedScan AI
 * Smart Esophageal Diagnosis System (SEDS)
 * Design Tokens — Typography Scale
 *
 * Author: Sasidhar A
 */

export const typography = {
  fontFamily: {
    sans: ["Inter", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "sans-serif"],
    mono: ["JetBrains Mono", "Fira Code", "monospace"],
  },
  sizes: {
    display: {
      fontSize: "2.5rem",       // 40px
      lineHeight: "3rem",       // 48px
      fontWeight: "700",
      letterSpacing: "-0.025em",
    },
    heading: {
      fontSize: "1.875rem",     // 30px
      lineHeight: "2.25rem",    // 36px
      fontWeight: "600",
      letterSpacing: "-0.02em",
    },
    title: {
      fontSize: "1.25rem",      // 20px
      lineHeight: "1.75rem",    // 28px
      fontWeight: "600",
      letterSpacing: "-0.01em",
    },
    body: {
      fontSize: "1rem",         // 16px
      lineHeight: "1.5rem",     // 24px
      fontWeight: "400",
      letterSpacing: "0em",
    },
    small: {
      fontSize: "0.875rem",     // 14px
      lineHeight: "1.25rem",    // 20px
      fontWeight: "400",
      letterSpacing: "0em",
    },
    caption: {
      fontSize: "0.75rem",      // 12px
      lineHeight: "1rem",       // 16px
      fontWeight: "500",
      letterSpacing: "0.01em",
    },
  },
} as const;

export type TypographyScale = keyof typeof typography.sizes;
