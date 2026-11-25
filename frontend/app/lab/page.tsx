import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { INNOVATION } from "@/lib/flags";
import LabView from "./LabView";

export const metadata: Metadata = { title: "Lab" };

export default function LabPage() {
  if (!INNOVATION) notFound();
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Lab</h1>
          <p className="lead">Capture frames from the camera for research sessions.</p>
        </div>
      </div>
      <LabView />
    </>
  );
}
