import React from "react";
import AppShell from "../components/layout/AppShell/AppShell";
import PatientQueueWidget from "./PatientQueueWidget";
import StatsGrid from "./StatsGrid";
import WelcomeHeader from "./WelcomeHeader";

export const DoctorDashboard: React.FC = () => {
  return (
    <AppShell
      role="DOCTOR"
      currentPath="/dashboard"
      breadcrumbs={[{ label: "Doctor Workspace", href: "/dashboard" }]}
    >
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Welcome Header */}
        <WelcomeHeader doctorName="Dr. Sarah Wilson" scheduledCount={24} pendingReviewCount={6} />

        {/* 4 Core KPI Stat Cards */}
        <StatsGrid />

        {/* Priority Patient Queue */}
        <PatientQueueWidget />
      </div>
    </AppShell>
  );
};

export default DoctorDashboard;
