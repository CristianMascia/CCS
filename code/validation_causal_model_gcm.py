import pandas as pd
import dowhy.gcm as gcm
import pickle
import os
import json

os.chdir(os.path.dirname(__file__))

causal_model_path = "./../data/causal_model/cm.pkl"

if not os.path.exists(causal_model_path):
    raise FileNotFoundError(f"Causal model file not found: {causal_model_path}")

with open(causal_model_path, "rb") as f:
    causal_model = pickle.load(f)

df = pd.read_csv("./../data/datasets/ASRS_train.csv").drop(columns=["Narrative"])
df = df.astype("string")
summary_evaluation = gcm.evaluate_causal_model(
    causal_model,
    df,
    compare_mechanism_baselines=False,
    evaluate_invertibility_assumptions=False,
    evaluate_overall_kl_divergence=True,
    evaluate_causal_structure=True,
)

out_path = "./../data/causal_model/summary_evaluation_cm.txt"

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary_evaluation, f, default=str, indent=2)
