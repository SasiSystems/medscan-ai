import sys

if hasattr(sys.stdout, 'reconfigure'):
  sys.stdout.reconfigure(encoding='utf-8')

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.core.database import Base, get_db
import backend.models  # noqa: F401
from backend.main import app

SQLALCHEMY_DATABASE_URL = 'sqlite://'
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={'check_same_thread': False},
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

print('Starting Phase 5.5 Production Hardening Tests... 🚀\n')

# 1. Test X-Request-ID Correlation Header
res_root = client.get('/')
assert res_root.status_code == 200
assert 'x-request-id' in res_root.headers
print(
    f"1. Request Logging & Correlation ID ({res_root.headers['x-request-id']}):"
    ' PASSED ✅'
)

# 2. Test Standardized Error Response Format (404 Error)
res_404 = client.get('/api/v1/non_existent_route')
assert res_404.status_code == 404
data_404 = res_404.json()
assert data_404['success'] is False
assert 'error' in data_404
assert data_404['error']['code'] == 'NOT_FOUND'
print('2. Global Exception Handler (Standardized Error Schema): PASSED ✅')

# 3. Test System Health Endpoint (/api/v1/health)
res_h1 = client.get('/api/v1/health')
assert res_h1.status_code == 200
assert res_h1.json()['status'] == 'healthy'
print('3. Overall System Health API: PASSED ✅')

# 4. Test Database Health Endpoint (/api/v1/health/database)
res_h2 = client.get('/api/v1/health/database')
assert res_h2.status_code == 200
assert res_h2.json()['database'] == 'connected'
print('4. Database Health Ping API: PASSED ✅')

# 5. Test AI Models Health Endpoint (/api/v1/health/models)
res_h3 = client.get('/api/v1/health/models')
assert res_h3.status_code == 200
assert 'registered_models_count' in res_h3.json()
print('5. AI Model Registry Health API: PASSED ✅')

# 6. Test File Storage Health Endpoint (/api/v1/health/storage)
res_h4 = client.get('/api/v1/health/storage')
assert res_h4.status_code == 200
assert res_h4.json()['status'] == 'healthy'
print('6. File Storage Accessibility API: PASSED ✅')

print(
    '\nAll 6 Phase 5.5 Production Hardening Tests PASSED Cleanly! 🎉'
)
