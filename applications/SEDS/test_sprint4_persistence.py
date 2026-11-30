import io
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from PIL import Image
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.core.database import Base, get_db
import backend.models  # noqa: F401
from backend.main import app

SQLALCHEMY_DATABASE_URL = "sqlite://"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=engine
)

Base.metadata.create_all(bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

print("Starting Sprint 4 Clinical Domain & Persistence Pipeline Tests... 🚀\n")

# 1. Register Authenticated User (Doctor)
reg_payload = {
    "full_name": "Dr. Marcus Vance",
    "email": "marcus.vance@medscan.ai",
    "password": "ClinicalPassword123!",
    "role": "DOCTOR",
}
res_reg = client.post("/api/v1/auth/register", json=reg_payload)
assert res_reg.status_code == 201
print("1. Doctor Registration: PASSED ✅")

# 2. Login Doctor
login_payload = {
    "email": "marcus.vance@medscan.ai",
    "password": "ClinicalPassword123!",
}
res_login = client.post("/api/v1/auth/login", json=login_payload)
assert res_login.status_code == 200
token = res_login.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}
print("2. Doctor Authentication & JWT Issuance: PASSED ✅")

# 3. Create Patient Record
patient_payload = {
    "patient_id": "PAT-2026-0099",
    "first_name": "Arthur",
    "last_name": "Pendelton",
    "gender": "MALE",
    "date_of_birth": "1975-06-15",
    "age": 51,
    "phone": "+19876543210",
    "blood_group": "O+",
}
res_patient = client.post(
    "/api/v1/patients/", json=patient_payload, headers=headers
)
assert res_patient.status_code == 201
patient_id = res_patient.json()["id"]
print("3. Patient Record Persistence: PASSED ✅")

# 4. Upload Medical Scan Image (Valid 640x480 PNG Image)
img = Image.new("RGB", (640, 480), color=(180, 50, 60))
img_buf = io.BytesIO()
img.save(img_buf, format="PNG")
img_buf.seek(0)

files = {"file": ("endoscopy_sample.png", img_buf, "image/png")}
data = {
    "patient_id": patient_id,
    "modality": "ENDOSCOPY",
    "notes": "Narrow-band imaging scan of lower esophageal mucosa",
}
res_scan = client.post(
    "/api/v1/scans/upload", data=data, files=files, headers=headers
)
assert res_scan.status_code == 201
scan_id = res_scan.json()["id"]
assert res_scan.json()["upload_status"] == "UPLOADED"
print("4. Scan Upload & File Storage Persistence: PASSED ✅")

# 5. Trigger AI Prediction Pipeline
res_pred = client.post(
    f"/api/v1/predictions/run/{scan_id}", headers=headers
)
assert res_pred.status_code == 201, f"Prediction run failed: {res_pred.text}"
pred_data = res_pred.json()
prediction_id = pred_data["id"]
assert pred_data["confidence_score"] > 0.90
assert pred_data["prediction_status"] == "COMPLETED"
print(
    f"5. AI Prediction Pipeline ({pred_data['predicted_class']},"
    f" {pred_data['confidence_score']*100:.1f}%): PASSED ✅"
)

# 6. Generate Clinical Diagnostic Report
res_report = client.post(
    f"/api/v1/reports/generate/{prediction_id}", headers=headers
)
assert res_report.status_code == 201
report_data = res_report.json()
assert report_data["report_status"] == "FINALIZED"
assert "SEDS_Report_" in report_data["report_pdf_path"]
print("6. Clinical Report Generation Persistence: PASSED ✅")

# 7. Fetch Clinical Report
res_get_report = client.get(
    f"/api/v1/reports/prediction/{prediction_id}", headers=headers
)
assert res_get_report.status_code == 200
assert res_get_report.json()["id"] == report_data["id"]
print("7. Report Retrieval Endpoint: PASSED ✅")

print(
    "\nAll 7 Clinical Domain & Persistence Pipeline Integration Tests PASSED"
    " Cleanly! 🎉"
)
