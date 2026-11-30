import React, { useState } from "react";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";

export interface PatientRecord {
  id: string;
  patientId: string;
  name: string;
  age: number;
  gender: string;
  priority: "HIGH" | "MEDIUM" | "LOW";
  status: "REGISTERED" | "SCAN_UPLOADED" | "AI_PROCESSING" | "REVIEW_REQUIRED" | "COMPLETED";
  aiClass: string;
  confidence: number;
  assignedDoctor: string;
  lastUpdated: string;
}

export const PatientQueue: React.FC = () => {
  const [searchQuery, setSearchQuery] = useState("");
  const [priorityFilter, setPriorityFilter] = useState<string>("ALL");

  const patients: PatientRecord[] = [
    {
      id: "1",
      patientId: "PAT-2026-0099",
      name: "Arthur Pendelton",
      age: 51,
      gender: "Male",
      priority: "HIGH",
      status: "REVIEW_REQUIRED",
      aiClass: "Early Esophageal Squamous Cell Carcinoma (ESCC)",
      confidence: 0.942,
      assignedDoctor: "Dr. Sarah Wilson",
      lastUpdated: "2 mins ago",
    },
    {
      id: "2",
      patientId: "PAT-2026-0104",
      name: "Elena Rostova",
      age: 44,
      gender: "Female",
      priority: "MEDIUM",
      status: "REVIEW_REQUIRED",
      aiClass: "Barrett's Esophagus with Low-Grade Dysplasia",
      confidence: 0.885,
      assignedDoctor: "Dr. Marcus Vance",
      lastUpdated: "12 mins ago",
    },
    {
      id: "3",
      patientId: "PAT-2026-0082",
      name: "Marcus Vance",
      age: 62,
      gender: "Male",
      priority: "LOW",
      status: "COMPLETED",
      aiClass: "Normal Esophageal Mucosa",
      confidence: 0.991,
      assignedDoctor: "Dr. Sarah Wilson",
      lastUpdated: "1 hour ago",
    },
    {
      id: "4",
      patientId: "PAT-2026-0112",
      name: "David Chen",
      age: 58,
      gender: "Male",
      priority: "HIGH",
      status: "AI_PROCESSING",
      aiClass: "Processing AI Model...",
      confidence: 0.0,
      assignedDoctor: "Dr. Sarah Wilson",
      lastUpdated: "Just now",
    },
  ];

  const filteredPatients = patients.filter((p) => {
    const matchesSearch =
      p.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      p.patientId.toLowerCase().includes(searchQuery.toLowerCase()) ||
      p.aiClass.toLowerCase().includes(searchQuery.toLowerCase());
    const matchesPriority = priorityFilter === "ALL" || p.priority === priorityFilter;
    return matchesSearch && matchesPriority;
  });

  return (
    <Card className="p-0 overflow-hidden">
      {/* Header & Controls */}
      <div className="p-4 border-b border-slate-100 dark:border-zinc-800 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="font-bold text-base text-slate-900 dark:text-slate-100">
            Patient Worklist Queue
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Active patient cases undergoing AI diagnosis & clinical reporting
          </p>
        </div>

        <div className="flex items-center gap-3">
          {/* Search Input */}
          <div className="relative">
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search patient, ID or diagnosis..."
              className="pl-8 pr-3 py-1.5 text-xs rounded-lg border border-slate-200 dark:border-zinc-800 bg-slate-50 dark:bg-zinc-800 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500 w-64"
            />
            <span className="absolute left-2.5 top-1.5 text-xs text-slate-400">🔍</span>
          </div>

          {/* Priority Filter */}
          <select
            value={priorityFilter}
            onChange={(e) => setPriorityFilter(e.target.value)}
            className="px-3 py-1.5 text-xs rounded-lg border border-slate-200 dark:border-zinc-800 bg-slate-50 dark:bg-zinc-800 text-slate-900 dark:text-slate-100 focus:outline-none"
          >
            <option value="ALL">All Priorities</option>
            <option value="HIGH">High Priority</option>
            <option value="MEDIUM">Medium Priority</option>
            <option value="LOW">Low Priority</option>
          </select>
        </div>
      </div>

      {/* Patient Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="bg-slate-50 dark:bg-zinc-800/50 border-b border-slate-100 dark:border-zinc-800 text-slate-500 uppercase font-semibold text-[10px]">
              <th className="py-3 px-4">Priority</th>
              <th className="py-3 px-4">Patient Name & Demographics</th>
              <th className="py-3 px-4">Patient ID</th>
              <th className="py-3 px-4">Workflow Status</th>
              <th className="py-3 px-4">AI Diagnostic Prediction</th>
              <th className="py-3 px-4">Confidence</th>
              <th className="py-3 px-4">Assigned Doctor</th>
              <th className="py-3 px-4 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-zinc-800">
            {filteredPatients.map((patient) => (
              <tr key={patient.id} className="hover:bg-slate-50/80 dark:hover:bg-zinc-800/40 transition-colors">
                <td className="py-3 px-4">
                  <Badge
                    variant={
                      patient.priority === "HIGH"
                        ? "danger"
                        : patient.priority === "MEDIUM"
                        ? "warning"
                        : "success"
                    }
                  >
                    {patient.priority}
                  </Badge>
                </td>
                <td className="py-3 px-4 font-semibold text-slate-900 dark:text-slate-100">
                  {patient.name}
                  <span className="ml-1 text-slate-400 font-normal">
                    ({patient.age}y, {patient.gender})
                  </span>
                </td>
                <td className="py-3 px-4 font-mono text-slate-500">{patient.patientId}</td>
                <td className="py-3 px-4">
                  <Badge
                    variant={
                      patient.status === "COMPLETED"
                        ? "success"
                        : patient.status === "AI_PROCESSING"
                        ? "ai"
                        : "secondary"
                    }
                  >
                    {patient.status.replace("_", " ")}
                  </Badge>
                </td>
                <td className="py-3 px-4 font-medium text-slate-800 dark:text-slate-200">
                  {patient.aiClass}
                </td>
                <td className="py-3 px-4 font-bold text-indigo-600 dark:text-indigo-400">
                  {patient.confidence > 0 ? `${(patient.confidence * 100).toFixed(1)}%` : "N/A"}
                </td>
                <td className="py-3 px-4 text-slate-600 dark:text-slate-300">
                  {patient.assignedDoctor}
                </td>
                <td className="py-3 px-4 text-right">
                  <Button size="sm" variant="secondary">
                    Open Case
                  </Button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
};

export default PatientQueue;
