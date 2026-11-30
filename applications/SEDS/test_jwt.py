import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from backend.utils.jwt import create_access_token, create_refresh_token, verify_token

payload = {
    "sub": "admin@medscan.ai",
    "role": "ADMIN",
}

access_token = create_access_token(payload)
refresh_token = create_refresh_token(payload)

print("Encoded Access Token:")
print(access_token)

print("\nVerified Access Token Payload:")
decoded = verify_token(access_token)
print(decoded)

print("\nVerified Refresh Token Payload:")
print(verify_token(refresh_token))

print("\nInvalid Token Check:")
print(verify_token("invalid.token.string"))
