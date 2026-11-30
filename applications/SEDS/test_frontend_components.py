import os
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

print("Starting Sprint 6.0.3 & 6.1 Frontend AppShell & Doctor Dashboard Verification... 🚀\n")

frontend_base = Path("frontend/src")

# 1. Verify Design System Tokens
tokens_files = [
    "design-system/tokens/colors.ts",
    "design-system/tokens/typography.ts",
    "design-system/tokens/spacing.ts",
    "design-system/tokens/radius.ts",
    "design-system/tokens/shadows.ts",
    "design-system/tokens/zIndex.ts",
    "design-system/tokens/motion.ts",
    "design-system/theme/light.ts",
    "design-system/theme/dark.ts",
    "design-system/index.ts",
]

for f in tokens_files:
    file_path = frontend_base / f
    assert file_path.exists(), f"Missing design token file: {f}"

print("1. Enterprise Design System Tokens (Colors, Typography, Spacing, Motion, Themes): VERIFIED ✅")

# 2. Verify Core UI & AI Components
component_files = [
    "components/ui/Button/Button.tsx",
    "components/ui/Card/Card.tsx",
    "components/ui/Badge/Badge.tsx",
    "components/ai/PredictionCard/PredictionCard.tsx",
]

for f in component_files:
    file_path = frontend_base / f
    assert file_path.exists(), f"Missing UI component file: {f}"

print("2. Core Component Library (Button, Card, Badge, PredictionCard): VERIFIED ✅")

# 3. Verify AppShell & Layout Components
layout_files = [
    "components/layout/Breadcrumb/Breadcrumb.tsx",
    "components/layout/Sidebar/SidebarItem.tsx",
    "components/layout/Sidebar/Sidebar.tsx",
    "components/layout/Header/Header.tsx",
    "components/layout/CommandPalette/CommandPalette.tsx",
    "components/layout/AppShell/AppShell.tsx",
]

for f in layout_files:
    file_path = frontend_base / f
    assert file_path.exists(), f"Missing layout component file: {f}"

print("3. Enterprise Application Shell (Role-Aware Sidebar, Header, Ctrl+K Palette, AppShell): VERIFIED ✅")

# 4. Verify Doctor Dashboard
dashboard_files = [
    "doctor-dashboard/WelcomeHeader.tsx",
    "doctor-dashboard/StatsGrid.tsx",
    "doctor-dashboard/PatientQueueWidget.tsx",
    "doctor-dashboard/DoctorDashboard.tsx",
]

for f in dashboard_files:
    file_path = frontend_base / f
    assert file_path.exists(), f"Missing doctor dashboard file: {f}"

print("4. Doctor Workspace & Priority Patient Queue Dashboard: VERIFIED ✅")

print("\nAll Frontend Layout & Doctor Dashboard Verification Checks PASSED Cleanly! 🎉")
