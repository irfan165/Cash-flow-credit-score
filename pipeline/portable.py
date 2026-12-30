"""Save an XGBoost model as JSON that loads identically on XGBoost 2.x and 3.x."""
import json
import re


def save_portable(booster, path):
    booster.save_model(str(path))
    m = json.loads(open(path, encoding="utf-8").read())
    lp = m["learner"]["learner_model_param"]
    # XGBoost >= 3.1 writes base_score as "[0.117]"; older versions misread that as 0.5.
    lp["base_score"] = re.sub(r"[\[\]]", "", lp["base_score"])
    open(path, "w", encoding="utf-8").write(json.dumps(m))
