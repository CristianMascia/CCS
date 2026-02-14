import pickle
import sys

sys.path.append("./code")
import os
import pandas as pd
import random
from openai import OpenAI
from utils import read_prompt_template, example2json
from string import Template
from dotenv import load_dotenv
import networkx as nx

os.chdir(os.path.dirname(__file__))

random.seed(42)

load_dotenv()


def generate_random_event(num=100):
    columns = pd.read_csv("./../../data/datasets/ASRS_train.csv").columns.tolist()
    columns.remove("Narrative")

    macro_columns = list(set([".".join(c.split(".")[:-1]) for c in columns]))
    structured_columns = {m: [c for c in columns if c.startswith(m + ".")] for m in macro_columns}

    def gen_event():
        selected_values = []

        for key, value in structured_columns.items():
            p = 0.6
            if key == "Results.":
                p = 0.7
            if random.random() > p:
                selected_values.append(random.choice(value))

        return {c: int(c in selected_values) for c in columns}

    df = pd.DataFrame([gen_event() for _ in range(num)], columns=columns)
    df.to_csv("./../../data/events/random_generations/random_events.csv", index=False)

    return df


def generate_random_narratives(df):
    for i, event in df.iterrows():
        cg = nx.DiGraph()
        cols = [col for col in df.columns if event[col] == 1]
        cols_selected = random.sample(cols, k=int(max(3, 0.3 * len(cols))))
        for c1 in cols_selected:
            for c2 in cols_selected:
                if c1 != c2:
                    a = random.random()
                    if a < 0.25:
                        cg.add_edge(c1, c2)
                    elif a < 0.5:
                        cg.add_edge(c2, c1)
        with open(f"./cg_narratives/rand_new_{i}.dot", "w") as f:
            f.write(nx.nx_pydot.to_pydot(cg).to_string())

        with open(f"./cg_narratives/rand_new_{i}.pkl", "wb") as f:
            pickle.dump(cg, f)


def __main__():
    # df = generate_random_event(num=100)
    df = pd.read_csv("./../../data/events/random_generations/random_events.csv")
    generate_random_narratives(df)


__main__()
