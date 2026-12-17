import numpy as np
import pandas as pd
from backend.ml.features import OrientationEstimator, extract_features

def frame(n=50):
    t=np.linspace(0,2*np.pi,n)
    return pd.DataFrame({"ax":np.sin(t),"ay":np.cos(t),"az":np.full(n,9.81),"gx":np.sin(t)*20,"gy":np.zeros(n),"gz":np.ones(n)})

def test_feature_extraction_has_statistics_and_magnitude():
    result=extract_features(frame())
    assert len(result)==34
    assert "ax_mean" in result and "acc_mag_std" in result and "acc_pitch" in result

def test_orientation_estimator_and_yaw_integration():
    estimator=OrientationEstimator()
    result=estimator.update({"ax":0,"ay":0,"az":9.81,"gx":0,"gy":0,"gz":10},.1)
    assert result["yaw_estimate"]==1

