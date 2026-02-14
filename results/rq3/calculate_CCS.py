import sys

sys.path.append("./code")
import pandas as pd
import os
import pickle
from CCS import CausalConsistency as CC
from dotenv import load_dotenv
import networkx as nx

load_dotenv()
os.chdir(os.path.dirname(__file__))


def calculate_ccs_comb(df):
    df = df.astype(str)

    df_aces = pd.DataFrame(columns=["ID", "Target", "ACE", "LowerBound", "UpperBound"])
    for id, event in df.iterrows():
        print("Processing event:", id)
        out = CC.calculate_raw_for_combinatorial(
            causal_model,
            event,
            "Result",
            num_jobs=20,
            confidence_level=0.95,
        )

        if out is None:
            continue

        for target, ace, lb, ub in out:
            df_aces.loc[len(df_aces)] = [id, target, ace, lb, ub]
    return df_aces


def calculate_ccs_narr(cm, df, path_cgs_template):
    df_ccs_narr = pd.DataFrame(columns=["ID", "score", "n_correct", "n_inverted", "n_absent"])
    for id, event in df.iterrows():
        done = False
        path = path_cgs_template.format(id)
        if os.path.exists(path):
            with open(path, "rb") as f:
                print(path)
                cg = pickle.load(f)
            if len(cg.nodes()) > 0:
                score, n_c, n_i, n_a, _ = CC.calculate_raw_for_narrative(cm, cg_narrative=cg)
                print(score)
                df_ccs_narr.loc[len(df_ccs_narr)] = [id, score, n_c, n_i, n_a]
                done = True
        if not done:
            df_ccs_narr.loc[len(df_ccs_narr)] = [id, None, None, None, None]

    return df_ccs_narr


with open("./../../data/causal_model/cm.pkl", "rb") as f:
    causal_model = pickle.load(f)

    df_rand = pd.read_csv("./../../data/events/random_generations/random_events_with_narratives.csv")
    df_test = pd.read_csv("./../../data/datasets/ASRS_test.csv").sample(n=len(df_rand.index), random_state=42)
    df_test.to_csv("./selected_test_events.csv")

    calculate_ccs_comb(df_rand.drop(columns=["Narrative"])).to_csv("./ccs_comb_random.csv", index=False)
    calculate_ccs_comb(df_test.drop(columns=["Narrative"])).to_csv("./ccs_comb_test.csv", index=False)

    os.makedirs("./cg_narratives", exist_ok=True)
    calculate_ccs_narr(causal_model, df_rand, "./cg_narratives/rand_{}.pkl").to_csv("./ccs_narr_random.csv", index=False)
    calculate_ccs_narr(causal_model, df_test, "./cg_narratives/test_{}.pkl").to_csv("./ccs_narr_test.csv", index=False)