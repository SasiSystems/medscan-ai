import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from backend.main import app
from backend.models.user import UserRole
from backend.schemas.auth import LoginRequest, RegisterRequest
from backend.schemas.token import TokenResponse
from backend.utils.jwt import create_access_token, create_refresh_token, verify_token
from backend.utils.password import hash_password, verify_password

print("Testing Authentication Layer Initialization... ✅\n")

# 1. Test Password Hashing
pass_plain = "DoctorSecretPassword123!"
hashed = hash_password(pass_plain)
assert verify_password(pass_plain, hashed) is True
assert verify_password("WrongPassword", hashed) is False
print("Password Hashing & Verification: PASSED ✅")

# 2. Test Token Generation
user_payload = {"sub": "00000000-0000-0000-0000-000000000001", "email": "doctor@medscan.ai", "role": "DOCTOR"}
acc_tok = create_access_token(user_payload)
ref_tok = create_refresh_token(user_payload)

dec_acc = verify_token(acc_tok)
dec_ref = verify_token(ref_tok)

assert dec_acc["type"] == "access"
assert dec_ref["type"] == "refresh"
assert dec_acc["email"] == "doctor@medscan.ai"
print("JWT Token Generation & Decoding: PASSED ✅")

# 3. Test API Routes Registry
routes = [route.path for route in app.routes]
expected_routes = [
    "/api/v1/auth/register",
    "/api/v1/auth/login",
    "/api/v1/auth/refresh",
    "/api/v1/auth/me",
    "/api/v1/auth/logout",
]

for er in expected_routes:
    assert er in routes, f"Missing route: {er}"
    print(f"Verified Route Registered: {er} ✅")

print("\nAuthentication Domain Sprint 3.4 Completed Successfully! 🎉")
