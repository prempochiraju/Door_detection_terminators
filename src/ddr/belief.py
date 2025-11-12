import pickle
from .config import MODEL_PATH, DOOR_STATES

print("[load] Loading Bayesian Network model...")
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found:\n  {MODEL_PATH}\n"
        f"Expected at: {MODEL_PATH.parent} (make sure sensor_fusion_model.pkl is there)"
    )

with open(MODEL_PATH, "rb") as mf:
    _model = pickle.load(mf)

try:
    PRIOR = _model["prior"]
    CPTS  = _model["cpts"]
except Exception as e:
    raise KeyError(
        "Model file did not contain expected keys 'prior' and 'cpts'. "
        "Double-check how the pickle was created."
    ) from e

def _normalize(d):
    s = sum(d.values()) or 1.0
    return {k: v / s for k, v in d.items()}

def belief_from_model(readings, pid_obs, prior=PRIOR, cpts=CPTS):
    """
    readings: dict of discretized sensors, e.g., {'IR1': bin, ...}
    pid_obs: tuple(intP, intI, intD)
    """
    post = dict(prior)

    # Sensor observations
    for feat, v in readings.items():
        locs, _, table = cpts.get(feat, ([], [], {}))
        for loc in post:
            post[loc] *= table.get(loc, {}).get(v, 1e-9)

    # PID observations
    for pid_feat, pid_val in zip(["P", "I", "D"], pid_obs):
        locs, _, table = cpts.get(pid_feat, ([], [], {}))
        for loc in post:
            post[loc] *= table.get(loc, {}).get(pid_val, 1e-9)

    post = _normalize(post)
    pdoor = sum(post.get(s, 0) for s in DOOR_STATES)
    pred  = max(post, key=post.get)
    return post, pdoor, pred
