import os
import json

os.chdir(os.path.dirname(__file__))

with open("./../data//event_structure.json", "r") as f:
    expected_json = json.load(f)


def parse_text(text):
    text = text.strip()
    start_idx = text.find("```json")

    if start_idx != -1:
        start_idx += len("```json")
        text = text[start_idx:].strip()
    else:
        start_idx = text.find("```")

        if start_idx != -1:
            start_idx += len("```")
            text = text[start_idx:].strip()

    end_idx = text.find("```", start_idx)

    if end_idx != -1:
        text = text[:end_idx].strip()

    if text[0] != "{":
        if text[0] != '"':
            text = '"' + text
        text = "{" + text

    if text[-1] != "}":
        if text[-1] != '"':
            text = text + '"'
        text = text + "}"

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # try to skip the text before the json object
        return parse_text(text[text[1:].find("{") + 1 :])


def check_json_keys(event):
    checked_event = {}

    for k, v in event.items():
        for expected_key in expected_json.keys():
            if expected_key.lower() == k.lower():
                checked_event[expected_key] = v
                break
    if len(checked_event.keys()) != len(expected_json.keys()):
        print("===== MISSING KEYS =====")
        missing_keys = [
            k for k in expected_json.keys() if k not in checked_event.keys()
        ]
        print("Missing keys:", missing_keys)
        print(event.keys())
        print("==========================")
        return None

    return checked_event


def check_json_values(event):
    checked_event = {}
    for k, values in event.items():
        if values.strip() == "":
            continue
        if k == "Narrative":
            checked_event[k] = values
            continue

        checked_vals = []

        splitted = values.split(";")
        if len(splitted) == 1:
            splitted = values.split(",")

        for val in [s.strip() for s in splitted]:
            possible_vals = []
            for expected_val in expected_json[k]:
                if expected_val.lower().replace(".", "").replace(
                    " ", ""
                ) == val.lower().replace(".", "").replace(" ", ""):
                    possible_vals = [expected_val]
                    break
                elif val.lower() in expected_val.lower():
                    possible_vals.append(expected_val)
            if len(possible_vals) == 1:
                checked_vals.append(possible_vals[0])

        checked_event[k] = "; ".join(checked_vals)
        if len(checked_vals) == 0:
            print(f"===== UNEXPECTED VALUE IN KEY {k} =====")
            print(f"Value: {values}")
            print(f"Possible: {possible_vals}")
            print(f"Expected values: {expected_json[k]}")
            print("=========================================")

    return checked_event


path_base = "./../data/events/llm_generations/"

num_err = 0
num_err1 = 0
tot = 0
for sft in ["no_ft", "ft"]:
    for ptype in ["zeroshot", "fewshot"]:
        path_ans = os.path.join(path_base, f"{sft}/{ptype}")

        anss = [
            a
            for a in os.listdir(path_ans)
            if a.startswith("ans_") and a.endswith(".txt")
        ]

        previous_parsed = [
            a
            for a in os.listdir(path_ans)
            if a.startswith("ans_") and a.endswith(".json")
        ]

        for pa in previous_parsed:
            os.remove(os.path.join(path_ans, pa))

        for ans in anss:
            tot += 1
            with open(os.path.join(path_ans, ans), "r") as f:
                j = parse_text(f.read())

                
                if j is not None:
                    j = check_json_keys(j)
                    
                    if j is not None:
                        j = check_json_values(j)
                        if j is None:
                            num_err1 += 1
                        with open(
                            os.path.join(path_ans, ans.replace(".txt", ".json")), "w"
                        ) as fjson:
                            json.dump(j, fjson, indent=4)
                    else:
                        print(f"Parsing error in file: {os.path.join(path_ans, ans)}")
                        num_err += 1
                else:
                    num_err += 1

# print(f"Total files processed: {num_err}")
# print(f"Percentage of parsing errors: {num_err/tot*100:.2f}%")

print(num_err)
