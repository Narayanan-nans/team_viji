import math

from fastapi.testclient import TestClient

from backend.main import app


def test_capture_load_correct_and_save_recovery():
    with TestClient(app) as client:
        patient = client.post('/api/patients', json={'name': 'Coaching scenario'}).json()
        selection = dict(patient_id=patient['id'], body_part='elbow', exercise='flexion', mode='simulation')

        def start(kind):
            response = client.post('/api/coaching/start', json={**selection, 'kind': kind})
            assert response.status_code == 200, response.text
            return response.json()

        assert client.post('/api/coaching/start', json={**selection, 'kind': 'live'}).status_code == 409
        capture = start('train')
        with client.websocket_connect(capture['websocket']) as socket:
            for _ in range(160):
                if socket.receive_json()['elapsed'] >= 7.1:
                    break
            else:
                raise AssertionError('Simulated capture did not complete')
        response = client.post(f"/api/coaching/{capture['id']}/finish")
        assert response.status_code == 200, response.text
        model = response.json()['model']
        assert model['metrics']['repetitions'] >= 2
        assert client.get('/api/coaching/reference', params=selection).json()['model']['id'] == model['id']
        assert client.get('/api/coaching/reference', params={**selection, 'exercise': 'extension'}).json()['model'] is None
        assert client.get('/api/coaching/reference', params={**selection, 'mode': 'hardware'}).json()['model'] is None

        live = start('live')
        assert live['model_id'] == model['id']
        with client.websocket_connect(live['websocket']) as socket:
            for _ in range(90):
                if socket.receive_json().get('rep_status') == 'correct':
                    break
            else:
                raise AssertionError('The reference replay did not match')
            assert client.post(f"/api/coaching/{live['id']}/variation", json={'quality': 'incorrect'}).is_success
            corrected = False
            for _ in range(100):
                packet = socket.receive_json()
                if packet['coaching']:
                    assert packet['deviation'] > 0.5
                    corrected = True
                if packet['rep_status'] == 'incorrect':
                    break
            else:
                raise AssertionError('The deviating repetition was not detected')
            assert corrected

        summary = client.post(f"/api/coaching/{live['id']}/finish").json()['summary']
        assert summary['correct_repetitions'] >= 1
        assert summary['incorrect_repetitions'] >= 1
        recovery = client.get(f"/api/recovery/{patient['id']}", params={'source': 'simulation'}).json()
        assert recovery['sessions'][0]['id'] == live['id']
        assert not client.get(f"/api/recovery/{patient['id']}", params={'source': 'hardware'}).json()['sessions']


def test_device_stream_can_train_a_separate_reference():
    with TestClient(app) as client:
        patient = client.post('/api/patients', json={'name': 'Device stream scenario'}).json()
        selection = dict(patient_id=patient['id'], body_part='wrist', exercise='pronation', mode='hardware')
        capture = client.post('/api/coaching/start', json={**selection, 'kind': 'train'}).json()

        with client.websocket_connect('/ws/device') as device:
            previous = 0.0
            for index in range(350):
                elapsed = max(0, index / 50 - 0.6)
                angle = 50 * math.sin(math.pi * elapsed / 2) ** 2
                frame = dict(timestamp=index * 20, ax=0, ay=0, az=9.81, gx=0, gy=0, gz=(angle - previous) * 50)
                device.send_json(frame)
                assert device.receive_json()['type'] == 'ack'
                previous = angle

        assert client.get('/api/device').json()['hardware_connected']
        response = client.post(f"/api/coaching/{capture['id']}/finish")
        assert response.status_code == 200, response.text
        assert response.json()['model']['metrics']['source'] == 'hardware'
        assert response.json()['model']['metrics']['repetitions'] == 3
        assert client.get('/api/coaching/reference', params={**selection, 'mode': 'simulation'}).json()['model'] is None
