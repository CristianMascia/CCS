import os
from string import Template
import pandas as pd
import json
import toml

os.chdir(os.path.dirname(os.path.abspath(__file__)))

path_template = "./../data/prompts/generation.toml"


output_cols = list(
    set(
        [
            c.split(".")[0]
            for c in pd.read_csv("./../data/datasets/ASRS_test.csv").columns.tolist()
        ]
    )
)


def read_prompt_template(file_path):
    with open(file_path, "r") as f:
        data = toml.load(f)
    return data["system"].strip(), data["user"].strip()


def example2json(example, narr=True):
    json_example = {}
    for dcol in output_cols:
        if dcol == "Narrative":
            continue
        val = []
        for c in example.index:
            if c.startswith(dcol):
                if example[c]:
                    val.append(c[len(dcol) + 1 :])
        json_example[dcol] = "; ".join(val)
    if narr:
        json_example["Narrative"] = example["Narrative"]
    return json.dumps(json_example, indent=2)


def get_zero_shot_prompt(seed=None):
    system, user = read_prompt_template(path_template)
    prompt_template = Template(user.replace('"Narrative": "",', '"Narrative": ""'))
    return system, prompt_template.substitute(example="")


def get_few_shot_prompt(n_examples=3, seed=42):
    system, user = read_prompt_template(path_template)
    prompt_template = Template(user.replace('"Narrative": "",', '"Narrative": ""'))

    df = pd.read_csv("./../data/datasets/ASRS_train.csv")
    examples_txt = "\nConsider the following examples:\n\n"
    for id, (_, example) in enumerate(
        df.sample(n=n_examples, random_state=seed).iterrows()
    ):
        examples_txt += f"Example {id+1} \n" + example2json(example) + "\n\n"

    return system, prompt_template.substitute(example=examples_txt)


def create_request(id, model, system_prompt, user_prompt):
    return {
        "custom_id": id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
    }
