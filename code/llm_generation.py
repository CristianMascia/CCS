from utils import get_zero_shot_prompt, get_few_shot_prompt
import os
from vllm_server import server
from openai import OpenAI
from tqdm import tqdm
from yarl import URL

path_output_base = "./../data/events/llm_generations/"
HOST = "127.0.0.1"
PORT = 8080
base_seed = 42
N_REPS = 20
TEMP = 0.6
MAX_TOKENS = 512


endpoint = str(URL.build(scheme="http", host=HOST, port=PORT) / "v1")

client = OpenAI(base_url=endpoint, api_key="")

base_llm = [
    ("CristianMascia/Llama-3.1-8B-Instruct-awq", "llama3_1"),
    ("CristianMascia/Ministral-8B-Instruct-2410-awq", "ministral"),
    ("Qwen/Qwen2.5-7B-Instruct-AWQ", "qwen2_5"),
]


def gen_no_ft():
    path_output = f"{path_output_base}/no_ft/"
    pbar = tqdm(range(len(base_llm) * N_REPS * 2), desc="Generation no_ft")

    for llm, llm_label in base_llm:
        with server(llm, host=HOST, port=PORT):
            for pfunc, ptype in [
                (get_zero_shot_prompt, "zeroshot"),
                (get_few_shot_prompt, "fewshot"),
            ]:

                path_out_pt = path_output + ptype + "/"
                os.makedirs(path_out_pt, exist_ok=True)

                for rep in range(N_REPS):
                    seed = base_seed + rep

                    system_prompt, prompt = pfunc(seed=seed)

                    with open(f"{path_out_pt}/prompt_{llm_label}_{rep}.txt", "w") as f:
                        f.write(prompt)

                    completion = client.chat.completions.create(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        model=llm,
                        max_tokens=MAX_TOKENS,
                        temperature=TEMP,
                    )

                    with open(
                        f"{path_out_pt}/ans_{llm_label}_{rep}.txt",
                        "w",
                    ) as f:
                        f.write(completion.choices[0].message.content.strip())

                    pbar.update(1)


def gen_ft():
    path_output = f"{path_output_base}/ft/"
    pbar = tqdm(range(len(base_llm) * N_REPS * 2), desc="Generation ft")

    for llm, label in base_llm:
        for pfunc, ptype in [
            (get_zero_shot_prompt, "zeroshot"),
            (get_few_shot_prompt, "fewshot"),
        ]:

            llm_1 = llm
            if llm.split("/")[0] == "Qwen":
                llm_1 = "CristianMascia/" + llm.split("/")[1]

            adapter_id = f"{llm_1}-ft-{ptype}-RESS"
            with server(llm, host=HOST, port=PORT, lora_adapter=adapter_id):
                path = path_output + ptype + "/"
                os.makedirs(path, exist_ok=True)

                for rep in range(N_REPS):
                    seed = base_seed + rep

                    system_prompt, prompt = pfunc(seed=seed)

                    with open(f"{path}/prompt_{label}_{rep}.txt", "w") as f:
                        f.write(prompt)

                    completion = client.chat.completions.create(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        model=llm,
                        max_tokens=MAX_TOKENS,
                        temperature=TEMP,
                    )

                    with open(
                        f"{path}/ans_{label}_{rep}.txt",
                        "w",
                    ) as f:
                        f.write(completion.choices[0].message.content.strip())

                    pbar.update(1)


gen_no_ft()
gen_ft()
