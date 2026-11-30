import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from backend.utils.password import hash_password, verify_password

pwd = "dummy-test-password-only"

hashed = hash_password(pwd)

print("Hashed Password:")
print(hashed)

print("\nVerification Results:")
print("Correct password check:", verify_password(pwd, hashed))
print("Wrong password check:", verify_password("wrongpassword", hashed))
