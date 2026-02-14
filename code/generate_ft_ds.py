import datasets
import os
from utils import get_zero_shot_prompt, get_few_shot_prompt, example2json
import pandas as pd
import random
import tqdm

os.chdir(os.path.dirname(os.path.realpath(__file__)))

data_dir = "./../data/"


def generate_dataset(func, save_path, size=1000):

    df = pd.read_csv(data_dir + "datasets/ASRS_train.csv")
    ds_dict = {"prompt": [""] * size, "output": [""] * size}

    for k in tqdm.tqdm(range(size)):
        prompt = func()
        answer_id = random.randint(0, len(df) - 1)
        answer = example2json(df.iloc[answer_id])

        ds_dict["prompt"][k] = prompt
        ds_dict["output"][k] = answer

    datasets.Dataset.from_dict(ds_dict).save_to_disk(save_path)


generate_dataset(get_few_shot_prompt, save_path=data_dir + "datasets/FT_fewshot_ds")
generate_dataset(get_zero_shot_prompt, save_path=data_dir + "datasets/FT_zeroshot_ds")
