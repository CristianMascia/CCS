from dagma.linear import DagmaLinear
import dowhy.gcm as gcm
import os
import pandas as pd
import networkx as nx
import itertools
import networkx as nx
import numpy as np
import pickle

os.chdir(os.path.dirname(os.path.abspath(__file__)))
path_cm_dir = "./../data/causal_models/"


def get_exclude_edges(nodes, mapping_col_rev):
    exclude_edges = []

    for a, b in itertools.combinations(nodes, 2):
        sa = ".".join(a.split(".")[:-1])
        sb = ".".join(b.split(".")[:-1])

        if sa == sb:
            exclude_edges.append((mapping_col_rev[a], mapping_col_rev[b]))
            exclude_edges.append((mapping_col_rev[b], mapping_col_rev[a]))

    for r in nodes:
        if r.startswith("Result"):
            for a in nodes:
                exclude_edges.append((mapping_col_rev[r], mapping_col_rev[a]))

    return tuple(set(exclude_edges))


def get_included_edges(nodes, mapping_col_rev):
    source_prefixes = (
        "Anomaly.",
        "Primary Problem.",
        "Contributing Factors / Situations.",
    )
    sources = [n for n in nodes if any(n.startswith(p) for p in source_prefixes)]
    results = [n for n in nodes if n.startswith("Result")]
    include_edges = []

    for s, r in [(s, r) for s in sources for r in results if s != r]:
        include_edges.append((mapping_col_rev[s], mapping_col_rev[r]))


df = pd.read_csv("./../data/datasets/ASRS_train.csv").drop(columns=["Narrative"])
mapping_col = {p: n for p, n in enumerate(df.columns)}
mapping_col_rev = {n: p for p, n in enumerate(df.columns)}

model = DagmaLinear(loss_type="logistic", verbose=True)

W_est = model.fit(
    df.to_numpy().astype(np.float64),
    exclude_edges=get_exclude_edges(df.columns, mapping_col_rev),
    include_edges=get_included_edges(df.columns, mapping_col_rev),
    w_threshold=0.0001,
)
G = nx.relabel_nodes(nx.DiGraph(W_est), mapping_col)

df = df.astype("string")

cm = gcm.StructuralCausalModel(G)
gcm.auto.assign_causal_mechanisms(cm, df)
gcm.fit(cm, df)

with open(os.path.join(path_cm_dir, "cm.pkl"), "wb") as f:
    pickle.dump(cm, f)
