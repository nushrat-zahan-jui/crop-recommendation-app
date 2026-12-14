import pandas as pd

def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["NPK_total"] = d["N"] + d["P"] + d["K"]
    d["N_share"] = d["N"] / (d["NPK_total"] + 1)
    d["P_share"] = d["P"] / (d["NPK_total"] + 1)
    d["K_share"] = d["K"] / (d["NPK_total"] + 1)
    d["N_P_ratio"] = d["N"] / (d["P"] + 1)
    d["N_K_ratio"] = d["N"] / (d["K"] + 1)
    d["P_K_ratio"] = d["P"] / (d["K"] + 1)
    d["temp_humidity"] = d["temperature"] * d["humidity"] / 100
    d["rain_humidity"] = d["rainfall"] * d["humidity"] / 100
    d["water_index"] = d["rainfall"] / (d["temperature"] + 1)
    d["ph_level"] = pd.cut(d["ph"], bins=[0, 6.0, 7.5, 14], labels=[0, 1, 2]).astype(int)
    return d
