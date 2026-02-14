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

    df_aces = pd.DataFrame(columns=["FT", "PTYPE", "LLM", "REP", "Target", "ACE", "LowerBound", "UpperBound"])
    for id, event in df.iterrows():
        ft = event["FT"]
        ptype = event["PTYPE"]
        llm = event["LLM"]
        rep = event["REP"]
        event.drop(["FT", "PTYPE", "LLM", "REP"], inplace=True)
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
            df_aces.loc[len(df_aces)] = [ft, ptype, llm, rep, target, ace, lb, ub]
    return df_aces


def extract_cg_from_narrative(cm, df, path_cgs):
    api_key = os.getenv("OPENAI_API_KEY")
    df_ccs_narr = pd.DataFrame(columns=["FT", "PTYPE", "LLM", "REP", "score", "n_correct", "n_inverted", "n_absent"])
    for id, event in df.iterrows():
        ft = event["FT"]
        ptype = event["PTYPE"]
        llm = event["LLM"]
        rep = event["REP"]

        cg = CC.extract_causal_graph_from_narrative(cm, event["Narrative"], api_key=api_key)
        if cg is not None:
            p = os.path.join(path_cgs, f"{llm}_{ft}_{ptype}_{rep}.pkl")
            with open(p, "wb") as f:
                pickle.dump(cg, f)
            nx.nx_agraph.write_dot(cg, os.path.join(path_cgs, f"{llm}_{ft}_{ptype}_{rep}.dot"))
    return df_ccs_narr

with open("./../../data/causal_model/cm.pkl", "rb") as f:
    causal_model = pickle.load(f)

    df = pd.read_csv("./all_llm_generation_events.csv")
    calculate_ccs_comb(df.drop(columns=["Narrative"])).to_csv("./ccs_comb_llm_gen.csv", index=False)

    os.makedirs("./cg_narratives", exist_ok=True)
    extract_cg_from_narrative(causal_model, df, "./cg_narratives/")
