import random
import pandas as pd
import sys
from collections import defaultdict

sys.path.append("./code/")
from CCS import CausalConsistency
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def get_group(col):
    return ".".join(col.split(".")[:-1])


def calc(aces):
    if not aces:
        return 0.0
    score_comb = 0.0
    for ace in aces:
        score = 0.0
        # low bound ci > 0
        if ace[2] <= 0.0:
            score = 0.0
        else:
            score = ace[1]
        score_comb += score

    return score_comb / len(aces)


with open("./../../data/causal_model/cm.pkl", "rb") as f:
    causal_model = pd.read_pickle(f)

df = pd.read_csv("./../../data/datasets/ASRS_test.csv").drop(columns=["Narrative"])


groups = {}
for col in df.columns:
    g = col.rsplit(".", 1)[0]
    groups.setdefault(g, []).append(col)


def alter_event(event, p):
    event_map = defaultdict(list)
    num_1 = 0
    for col in df.columns:
        if str(event[col]) == "1":
            event_map[get_group(col)].append(col)
            num_1 += 1

    num = max(1, int(p * len(event_map.keys())))
    selected_groups = random.sample(list(event_map.keys()), num)

    for sg in selected_groups:
        sc_to_0 = random.choice(event_map[sg])
        cols_0 = [col for col in df.columns if col.startswith(sg + ".") and str(event[col]) != "1"]
        if len(cols_0) != 0:
            event[random.choice(cols_0)] = 1
        event[sc_to_0] = 0

    return event


random.seed(42)
selected_event_indexs = random.sample(range(len(df)), 100)

import time

start = time.time()
df_values = pd.DataFrame(columns=["rep", "event_id", "perc", "score"])
df_values_raw = pd.DataFrame(columns=["rep", "event_id", "perc", "target", "ACE", "LowerBound", "UpperBound"])
for rep in range(5):
    random.seed(42 + rep)
    for event_id in selected_event_indexs:
        for p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
            event = df.loc[event_id, :].copy()

            if p > 0.01:
                event = alter_event(event, p)
            score_raws = CausalConsistency.calculate_raw_for_combinatorial(causal_model, event, "Result.")
            score = calc(score_raws)
            df_values.loc[len(df_values)] = [str(rep), str(event_id), p, score]
            if score_raws is not None:
                for ace in score_raws:
                    df_values_raw.loc[len(df_values_raw)] = [str(rep), str(event_id), p] + list(ace)

    df_values.to_csv("monotonicity_results.csv", index=False)
    df_values_raw.to_csv("monotonicity_results_raw.csv", index=False)

print("Total time:", time.time() - start)
