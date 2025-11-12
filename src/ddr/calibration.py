import numpy as np
from scipy.optimize import curve_fit

# Empirical calibration points
_readings = np.array([2525,1560,1060,660,520,350,270,200,150,120,90,70,50,40,30,24,15])
_distances = np.array([1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9])

def _model_function(r, A, B):
    return A + B * np.log(r)

_params, _ = curve_fit(_model_function, _readings, _distances)
A_CALIB, B_CALIB = float(_params[0]), float(_params[1])

def prox_to_cm(sensor_reading: float) -> float:
    """Convert raw proximity to centimeters using log fit; clamp to 50 cm."""
    try:
        if sensor_reading and sensor_reading > 0:
            d = A_CALIB + B_CALIB * np.log(sensor_reading)
            if np.isinf(d) or np.isnan(d):
                return 50.0
            return min(round(float(d), 2), 50.0)
    except Exception:
        return 50.0
    return 50.0

def cm_to_bin12(cm: float) -> int:
    """Discretize distance to 12 bins [0..11] by rounding cm and clamping."""
    return int(max(0, min(11, int(round(cm)))))
