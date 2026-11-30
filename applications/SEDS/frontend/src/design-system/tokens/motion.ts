/**
 * MedScan AI
 * Smart Esophageal Diagnosis System (SEDS)
 * Design Tokens — Motion System & Animation Curves
 *
 * Author: Sasidhar A
 */

export const motion = {
  durations: {
    fast: "150ms",     // Hover, Button Click, Micro-interactions
    normal: "250ms",   // Modal Open, Drawer Slide, Tab Switch
    slow: "400ms",     // Page Transition, Hero Animations
  },
  easings: {
    standard: "cubic-bezier(0.4, 0.0, 0.2, 1)",      // Natural in-out
    accelerate: "cubic-bezier(0.4, 0.0, 1, 1)",      // Exit transitions
    decelerate: "cubic-bezier(0.0, 0.0, 0.2, 1)",    // Entrance transitions
  },
} as const;
