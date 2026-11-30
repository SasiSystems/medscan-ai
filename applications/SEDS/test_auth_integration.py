import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.core.database import Base, get_db

# Explicitly import all ORM models to populate Base.metadata
import backend.models  # noqa: F401
from backend.models.user import User  # noqa: F401
from backend.models.doctor import Doctor  # noqa: F401
from backend.models.patient import Patient  # noqa: F401

from backend.main import app

# Create shared in-memory SQLite database using StaticPool
SQLALCHEMY_DATABASE_URL = "sqlite://"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create all tables in memory
Base.metadata.create_all(bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

print("Starting End-to-End Authentication Integration Tests... 🚀\n")

# 1. Register User
register_payload = {
    "full_name": "Dr. Sarah Connor",
    "email": "sarah.connor@medscan.ai",
    "password": "SecurePassword123!",
    "role": "DOCTOR",
    "phone": "+1234567890",
}
res = client.post("/api/v1/auth/register", json=register_payload)
assert res.status_code == 201, f"Registration failed: {res.text}"
user_data = res.json()
assert user_data["email"] == "sarah.connor@medscan.ai"
assert "id" in user_data
print("1. User Registration API (POST /api/v1/auth/register): PASSED ✅")

# 2. Duplicate Registration Rejection
res_dup = client.post("/api/v1/auth/register", json=register_payload)
assert res_dup.status_code == 400
assert "already exists" in res_dup.json()["detail"]
print("2. Duplicate Email Protection: PASSED ✅")

# 3. Invalid Login Attempt
login_fail_payload = {
    "email": "sarah.connor@medscan.ai",
    "password": "WrongPassword123!",
}
res_fail = client.post("/api/v1/auth/login", json=login_fail_payload)
assert res_fail.status_code == 401
assert "Invalid email or password" in res_fail.json()["detail"]
print("3. Invalid Login Prevention: PASSED ✅")

# 4. Successful Login Attempt
login_success_payload = {
    "email": "sarah.connor@medscan.ai",
    "password": "SecurePassword123!",
}
res_login = client.post("/api/v1/auth/login", json=login_success_payload)
assert res_login.status_code == 200
tokens = res_login.json()
assert "access_token" in tokens
assert "refresh_token" in tokens
assert tokens["token_type"] == "bearer"
print("4. Valid Login & Token Generation (POST /api/v1/auth/login): PASSED ✅")

# 5. Protected Route Access Without Token
res_me_unauth = client.get("/api/v1/auth/me")
assert res_me_unauth.status_code in [401, 403]
print("5. Protected Route Guard (Unauthenticated): PASSED ✅")

# 6. Protected Route Access With Bearer Token
headers = {"Authorization": f"Bearer {tokens['access_token']}"}
res_me = client.get("/api/v1/auth/me", headers=headers)
assert res_me.status_code == 200
me_data = res_me.json()
assert me_data["email"] == "sarah.connor@medscan.ai"
assert me_data["role"] == "DOCTOR"
print("6. Authenticated User Profile (GET /api/v1/auth/me): PASSED ✅")

# 7. Token Rotation (POST /api/v1/auth/refresh)
refresh_payload = {"refresh_token": tokens["refresh_token"]}
res_refresh = client.post("/api/v1/auth/refresh", json=refresh_payload)
assert res_refresh.status_code == 200
new_tokens = res_refresh.json()
assert new_tokens["access_token"] != tokens["access_token"]
assert new_tokens["refresh_token"] != tokens["refresh_token"]
print("7. Refresh Token Rotation (POST /api/v1/auth/refresh): PASSED ✅")

# 8. User Logout (POST /api/v1/auth/logout)
res_logout = client.post("/api/v1/auth/logout", headers=headers)
assert res_logout.status_code == 200
assert res_logout.json()["status"] == "success"
print("8. User Logout (POST /api/v1/auth/logout): PASSED ✅")

print("\nAll 8 Authentication Integration Tests PASSED Cleanly! 🎉")
