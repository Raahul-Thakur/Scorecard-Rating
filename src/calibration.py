import numpy as np
from sklearn.calibration import CalibratedClassifierCV

def calibrate_model(base_model, X_train, y_train, method="isotonic", cv=5):
    """
    method: 'isotonic' or 'sigmoid'
    returns calibrated model with predict_proba = calibrated PD
    """
    calib = CalibratedClassifierCV(base_model, method=method, cv=cv)
    calib.fit(X_train, y_train)
    return calib

def pd_from_proba(y_prob):
    return np.clip(y_prob, 1e-6, 1 - 1e-6)
