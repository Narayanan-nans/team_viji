import numpy as np
import pandas as pd
from backend.ml.preprocessing import validate_dataset
from backend.ml.trainer import train_random_forest

def training_frame():
    records=[]
    for label,offset in (("correct",0),("incorrect",4)):
        for i in range(250):
            phase=i/15
            records.append({"label":label,"ax":np.sin(phase)+offset,"ay":np.cos(phase),"az":9.81,"gx":np.cos(phase)*20+offset,"gy":0.1,"gz":0.2})
    return pd.DataFrame(records)

def test_validation_rejects_single_label():
    one=training_frame();one["label"]="correct"
    try: validate_dataset(one)
    except ValueError as exc: assert "two labels" in str(exc)
    else: raise AssertionError("Expected validation failure")

def test_train_and_predict():
    frame=training_frame();model,metrics=train_random_forest(frame,50)
    assert metrics["accuracy"]>=.5
    from backend.ml.trainer import build_feature_table
    x,_=build_feature_table(frame,50)
    assert model.predict(x.head(1))[0] in {"correct","incorrect"}

