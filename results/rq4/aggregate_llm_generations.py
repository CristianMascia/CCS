import os
import json

os.chdir(os.path.dirname(__file__))

import pandas as pd

cols = ["FT", "PTYPE", "LLM", "REP"] + pd.read_csv("./../../data/datasets/ASRS_test.csv").columns.tolist()

df = pd.DataFrame(columns=cols)
for ft in ["ft", "no_ft"]:
    for ptype in ["zeroshot", "fewshot"]:
        events = [e for e in os.listdir(f"./../../data/events/llm_generations/{ft}/{ptype}/") if e.endswith(".json")]
        for event_file in events:
            llm_name = event_file.replace(".json", "").replace("ans_", "").split("_")
            rep = llm_name[-1]
            llm_name = "_".join(llm_name[:-1])

            with open(f"./../../data/events/llm_generations/{ft}/{ptype}/{event_file}", "r") as fin:
                event = json.load(fin)
                j_event = {"FT": ft, "PTYPE": ptype, "LLM": llm_name, "REP": rep}
                for k, values in event.items():
                    if k == "Narrative":
                        j_event[k] = values
                        continue
                    for val in values.split(";"):
                        col = f"{k.strip()}.{val.strip()}"
                        if col not in cols:
                            print("Missing column:", col)
                        j_event[col] = "1"

                df.loc[len(df)] = j_event
df.fillna("0", inplace=True)

df.to_csv("./all_llm_generation_events.csv", index=False)
