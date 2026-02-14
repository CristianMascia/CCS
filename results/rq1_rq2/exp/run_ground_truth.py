import networkx as nx
import pandas as pd
import random
from itertools import product
import numpy as np
import os
from collections import defaultdict
import dowhy.gcm as gcm
import scipy.stats as sci
import pickle

os.chdir(os.path.dirname(os.path.abspath(__file__)))

order_criteria = lambda x: int(x[1:])


def save_graph(G, path):
    nx.nx_pydot.to_pydot(G).write(path + ".dot")
    nx.write_gml(G, path + ".gml")


class BernulliNoFit(gcm.stochastic_models.StochasticModel):
    def __init__(self, p):
        super().__init__()
        self.p = p
        self.bernulli = gcm.stochastic_models.ScipyDistribution(sci.bernoulli, p=p)

    def draw_samples(self, num_samples):
        return self.bernulli.draw_samples(num_samples)

    def fit(self, X):
        pass

    def clone(self):
        return BernulliNoFit(self.p)


class BinaryThresholdModel(gcm.ml.PredictionModel):
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def fit(self, X, Y):
        pass

    def predict(self, X):
        return (X >= self.threshold).astype(int)

    def clone(self):
        return BinaryThresholdModel(self.threshold)


class ANDModel(gcm.PostNonlinearModel):
    def __init__(self, prediction_model, alpha, var, threshold=0.5):
        self.threshold = threshold
        self.var = var
        noise_model = gcm.stochastic_models.ScipyDistribution(sci.uniform, loc=-alpha, scale=2 * alpha)
        super().__init__(prediction_model, noise_model, gcm.ml.regression.InvertibleIdentityFunction())

    def evaluate(self, parent_samples, noise_samples):
        # print("---------------")
        # print(self.var)
        # print(parent_samples)
        # print(np.all((parent_samples + noise_samples) >= self.threshold, axis=1).astype(int).reshape(-1, 1))
        # print("---------------")
        return np.all((parent_samples + noise_samples) >= self.threshold, axis=1).astype(int)


def build_cm(G, alpha):
    cm = gcm.StructuralCausalModel(G)
    for n in G.nodes:
        if next(G.predecessors(n), None) is None:
            cm.set_causal_mechanism(n, BernulliNoFit(0.5))
        else:
            cm.set_causal_mechanism(n, ANDModel(BinaryThresholdModel(), alpha, n))

    # fake fit
    gcm.fit(cm, pd.DataFrame(columns=G.nodes))
    return cm


# TODO: set parameters proportional to inputs
def generate_patterns(num_S, num_A, num_R):
    svars = [f"S{i}" for i in range(num_S)]
    avars = [f"A{i}" for i in range(num_A)]
    rvars = [f"R{i}" for i in range(num_R)]

    psample_ar = (3, 6)
    psample_sr = (1, 3)
    psample_sa = (3, 4)

    G = nx.DiGraph()
    rpatterns = defaultdict(list)
    apatterns = defaultdict(list)
    for r in rvars:
        for s in sorted(random.sample(svars, k=random.randint(*psample_sr))):
            G.add_edge(s, r)
            rpatterns[r].append(s)

        for a in sorted(random.sample(avars, k=random.randint(*psample_ar))):
            G.add_edge(a, r)
            rpatterns[r].append(a)

    for a in avars:
        rconnected = [r for r in rvars if G.has_edge(a, r)]
        svars_possible = [s for s in svars if not any(G.has_edge(s, r) for r in rconnected)]

        psample_sa_u = (min(psample_sa[0], len(svars_possible)), min(psample_sa[1], len(svars_possible)))

        for s in sorted(random.sample(svars_possible, k=random.randint(*psample_sa_u))):
            G.add_edge(s, a)
            apatterns[a].append(s)

    # Pruning common ancestors
    # a to r
    a_common_to_r = []
    for r in rvars:
        a_common_to_r.append(set([v for v in rpatterns[r] if v.startswith("A")]))

    for a_common in set.intersection(*a_common_to_r):
        r = random.choice(rvars)
        rpatterns[r].remove(a_common)
        G.remove_edge(a_common, r)

    # s to r

    s_common_to_r = []
    for r in rvars:
        temp = []
        for v in rpatterns[r]:
            if v.startswith("A"):
                temp.extend(apatterns[v])
            else:
                temp.append(v)
        s_common_to_r.append(set(temp))

    s_common_to_r = set.intersection(*s_common_to_r)

    for s_common in s_common_to_r:
        check = True
        for r in sorted(rvars):
            check = True
            edges_to_remove = []
            for a in [t for t in rpatterns[r] if t.startswith("A")]:
                pre = list(G.predecessors(a))
                if s_common in pre:
                    if len(pre) <= 2:
                        check = False
                    else:
                        edges_to_remove.append(a)
            if len(edges_to_remove) == 0:
                check = False
            if check:
                break
        if not check:
            # removing a direct edge between s and r
            for r in sorted(rvars, key=lambda x: len(rpatterns[x]), reverse=True):

                if s_common in rpatterns[r]:
                    rpatterns[r].remove(s_common)
                    G.remove_edge(s_common, r)
                    break
        else:
            for a in edges_to_remove:
                G.remove_edge(s_common, a)
                apatterns[a].remove(s_common)

    patterns = [""] * len(rvars)
    for i, r in enumerate(rvars):
        for a in rpatterns[r]:
            if a.startswith("A"):
                patterns[i] += " and ".join(apatterns[a]) + f" => {a}; "
        patterns[i] += " and ".join(rpatterns[r]) + f" => {r}"

    return G, patterns


def generates_events(patterns, vars):
    a_vars = [v for v in vars if v.startswith("A")]
    s_vars = [v for v in vars if v.startswith("S")]
    r_vars = [v for v in vars if v.startswith("R")]
    a_vars.sort(key=order_criteria)
    s_vars.sort(key=order_criteria)
    r_vars.sort(key=order_criteria)

    base_r_event = {r: 0 for r in r_vars}

    patterns_map = {}
    max_free_vars = -1
    for patt in patterns:
        r_target = patt.split("=>")[-1].strip()
        base_event = base_r_event.copy()
        base_event[r_target] = 1
        s_vars_in_patt = []
        s_others_vars = []
        for v in s_vars:
            if f"{v} " in patt:
                base_event[v] = 1
                s_vars_in_patt.append(v)
            else:
                s_others_vars.append(v)

        max_free_vars = max(max_free_vars, len(s_others_vars), len(s_vars_in_patt))
        patterns_map[r_target] = (base_event, s_vars_in_patt, s_others_vars)

    free_vars = np.array(list(product([0, 1], repeat=max_free_vars)), dtype=int)

    rows = []

    for r_target, (base_event, vars_in_patt, others_vars) in patterns_map.items():
        free_vars_used = free_vars[: pow(2, len(others_vars)), -len(others_vars) :]

        for fv in free_vars_used:
            event = {**{others_vars[i]: fv[i] for i in range(len(others_vars))}, **base_event}
            rows.append({**event, "isValid": 1})

            for fv_false in free_vars[: pow(2, len(vars_in_patt)) - 1, -len(vars_in_patt) :]:
                for k, val in enumerate(fv_false):
                    event[vars_in_patt[k]] = val
                rows.append({**event, "isValid": 0})

    return pd.DataFrame(rows, columns=s_vars + r_vars + ["isValid"], dtype=int)


def calculate_score(
    cm, event, num_intervention_samples=1000, num_bootstrap_resamples=20, num_jobs=20, confidence_level=0.95
):
    target = [var for var in event.keys() if var.startswith("R") if event[var] == 1][0]
    int_alt = {
        n: lambda _, v=n: event[v]
        for n in event.keys()
        if n != target and n.startswith("S") and nx.has_path(cm.graph, n, target)
    }
    int_ref = {
        n: lambda _: 0 for n in event.keys() if n != target and n.startswith("S") and nx.has_path(cm.graph, n, target)
    }

    ace_val, ci = gcm.confidence_intervals(
        lambda: gcm.average_causal_effect(
            cm,
            target,
            interventions_alternative=int_alt,
            interventions_reference=int_ref,
            num_samples_to_draw=num_intervention_samples,
        ),
        n_jobs=num_jobs,
        num_bootstrap_resamples=num_bootstrap_resamples,
        confidence_level=confidence_level,
    )

    # low bound ci <= 0
    if ci[0][0] <= 0.0:
        score = 0.0
    else:
        score = ace_val[0]
    return target, ace_val[0], ci[0][0], ci[0][1], score


def run_experiment(cm, events):
    rows_out_raw = []
    for index, event in events.iterrows():
        event_dict = event.to_dict()
        isValid = event_dict["isValid"]
        del event_dict["isValid"]
        target, ace, ci_low, ci_high, score = calculate_score(cm, event_dict)
        rows_out_raw.append([index, score, target, ace, ci_low, ci_high, isValid])
    return pd.DataFrame(rows_out_raw, columns=["ID", "SCORE", "TARGET", "ACE", "CI_LOW", "CI_HIGH", "isValid"])


def __main__():
    generate_events_flag = True
    path_dir = "rep{rep}/"
    path_graph = path_dir + "graph"
    path_patterns_file = path_dir + "patterns.txt"
    path_events_file = path_dir + "events_generated.csv"
    path_exp_file = "./experiments_results.csv"
    path_event_sampled = path_dir + "events_sampled.csv"
    NUM_EVENTS = 100

    experiments_df = []
    for rep in range(5):
        random.seed(42 + rep)
        if generate_events_flag:
            os.makedirs(path_dir.format(rep=rep), exist_ok=True)

            G, patterns = generate_patterns(20, 10, 5)
            with open(path_patterns_file.format(rep=rep), "w") as f:
                for p in patterns:
                    f.write(p + "\n")

            save_graph(G, path_graph.format(rep=rep))
            events = generates_events(patterns, list(G.nodes()))
            events.to_csv(path_events_file.format(rep=rep), index=False)
        else:
            events = pd.read_csv(path_events_file.format(rep=rep))
            G = nx.read_gml(path_graph.format(rep=rep) + ".gml")

        true_events = events[events["isValid"] == 1].reset_index(drop=True)
        fake_events = events[events["isValid"] == 0].reset_index(drop=True)

        true_events_sampled = true_events.sample(n=NUM_EVENTS, random_state=42)
        fake_events_sampled = fake_events.sample(n=NUM_EVENTS, random_state=42)
        events_sampled = pd.concat([true_events_sampled, fake_events_sampled]).reset_index(drop=True)

        events_sampled.to_csv(path_event_sampled.format(rep=rep), index=False)

        for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            cm = build_cm(G, alpha)
            with open(path_dir.format(rep=rep) + f"cm_alpha{alpha}.pkl", "wb") as f:
                pickle.dump(cm, f)

            df_exp = run_experiment(cm, events_sampled)
            df_exp["REP"] = rep
            df_exp["ALPHA"] = alpha
            experiments_df.append(df_exp)

    cols = experiments_df[0].columns.tolist()
    cols = ["REP", "ALPHA"] + [c for c in cols if c not in ["REP", "ALPHA"]]

    pd.concat(experiments_df)[cols].to_csv(path_exp_file, index=False)
    # TODO: generate cm obtained with our pipeline


__main__()
