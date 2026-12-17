from fastapi.testclient import TestClient
from backend.main import app

def test_health_and_body_parts():
    with TestClient(app) as client:
        assert client.get('/api/health').status_code==200
        parts=client.get('/api/body-parts').json()
        assert {x['id'] for x in parts} >= {'shoulder','elbow','wrist','hip','knee','ankle'}

def test_patient_creation():
    with TestClient(app) as client:
        result=client.post('/api/patients',json={'name':'Patient Test','notes':''})
        assert result.status_code==201
        assert result.json()['id'].startswith('PAT-')

