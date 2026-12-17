from backend.services.hardware import ForceSensor, ResistanceController
from backend.services.session_service import RepetitionDetector, reliability

def test_reliability_is_repetition_based():
    assert reliability(9,10)==90
    assert reliability(0,0)==0

def test_repetition_needs_peak_then_neutral():
    detector=RepetitionDetector(neutral=10,peak=40)
    assert not detector.update(5)
    assert not detector.update(50)
    assert detector.update(8)

def test_resistance_limits_and_force_trip():
    controller=ResistanceController(); assert controller.set_resistance(1000)<=100
    sensor=ForceSensor(10)
    try: sensor.validate(11)
    except OverflowError: pass
    else: raise AssertionError("Force safety limit did not trip")

