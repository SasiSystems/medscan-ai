/**
 * MedScan AI
 * Smart Esophageal Diagnosis System (SEDS)
 * Design Tokens — Colors & Semantic Role Palette
 *
 * Author: Sasidhar A
 */

export const colors = {
  light: {
    // Brand & Primary Roles
    primary: "#0F172A",          // Slate 900
    primaryHover: "#1E293B",     // Slate 800
    secondary: "#3B82F6",        // Medical Blue 500
    secondaryHover: "#2563EB",   // Medical Blue 600

    // Surface & Layout
    background: "#FAFAFA",       // Neutral Gray 50
    surface: "#FFFFFF",          // Pure White Card Background
    surfaceHover: "#F8FAFC",     // Slate 50
    border: "#E2E8F0",           // Slate 200
    borderHover: "#CBD5E1",      // Slate 300
    muted: "#F1F5F9",            // Slate 100

    // Typography Roles
    textPrimary: "#0F172A",      // High contrast title text
    textSecondary: "#64748B",    // Subtitle & label text
    textMuted: "#94A3B8",        // Disabled & placeholder text

    // Semantic Status Colors
    success: "#10B981",          // Emerald 500
    successBg: "#ECFDF5",        // Emerald 50
    warning: "#F59E0B",          // Amber 500
    warningBg: "#FFFBEB",        // Amber 50
    danger: "#EF4444",           // Red 500
    dangerBg: "#FEF2F2",         // Red 50
    info: "#3B82F6",             // Blue 500
    infoBg: "#EFF6FF",           // Blue 50

    // Domain Specific Medical & AI Accents
    aiBlue: "#6366F1",           // Indigo 500 (AI Processing Accent)
    clinicalGreen: "#059669",    // Medical Clinical Validation Green
    criticalRed: "#DC2626",      // Urgent Malignant Lesion Alert Red
  },
  dark: {
    // Brand & Primary Roles
    primary: "#F8FAFC",          // Slate 50
    primaryHover: "#E2E8F0",     // Slate 200
    secondary: "#60A5FA",        // Medical Blue 400
    secondaryHover: "#3B82F6",   // Medical Blue 500

    // Surface & Layout
    background: "#09090B",       // Deep Obsidian
    surface: "#121215",          // Dark Card Surface
    surfaceHover: "#1C1C21",     // Slightly lighter dark card
    border: "#27272A",           // Dark Slate Border
    borderHover: "#3F3F46",      // Dark Slate Hover Border
    muted: "#18181B",            // Dark Muted Surface

    // Typography Roles
    textPrimary: "#F8FAFC",      // High contrast white text
    textSecondary: "#A1A1AA",    // Dark secondary text
    textMuted: "#71717A",        // Dark muted placeholder

    // Semantic Status Colors
    success: "#34D399",          // Emerald 400
    successBg: "#064E3B",        // Emerald 900 Dark
    warning: "#FBBF24",          // Amber 400
    warningBg: "#78350F",        // Amber 900 Dark
    danger: "#F87171",           // Red 400
    dangerBg: "#7F1D1D",         // Red 900 Dark
    info: "#60A5FA",             // Blue 400
    infoBg: "#1E3A8A",           // Blue 900 Dark

    // Domain Specific Medical & AI Accents
    aiBlue: "#818CF8",           // Indigo 400
    clinicalGreen: "#10B981",    // Emerald 500
    criticalRed: "#EF4444",      // Red 500
  },
} as const;

export type ColorTokens = typeof colors.light;
