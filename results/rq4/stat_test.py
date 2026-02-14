import pandas as pd
import os
from scipy.stats import ranksums

a = 0.05
os.chdir(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv("./ccs_scores.csv")

target = "CCS_comb"


print("======= Importance of Finetuning on llama 3-shot=======")
df_best = df[(df["LLM"] == "llama3_1") & (df["PTYPE"] == "fewshot")]
df_best = df_best.drop(columns=["LLM", "PTYPE", "REP"])

test = ranksums(df_best[df_best["FT"] == "ft"][target], df_best[df_best["FT"] == "no_ft"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")

print("======= Importance of Prompting =======")
df_prompt = df.drop(columns=["LLM", "FT", "REP"])
test = ranksums(df_prompt[df_prompt["PTYPE"] == "fewshot"][target], df_prompt[df_prompt["PTYPE"] == "zeroshot"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")



print("======= Importance of Finetuning =======")
df_ft = df.drop(columns=["LLM", "PTYPE", "REP"])
test = ranksums(df_ft[df_ft["FT"] == "ft"][target], df_ft[df_ft["FT"] == "no_ft"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")





import scipy.stats as stats
#LLM impact

llama_df = df[df['LLM'] == 'llama3_1']
ministral_df = df[df['LLM'] == 'ministral']
qwen_df = df[df['LLM'] == 'qwen2_5']

llama_df_avg_rep = llama_df.groupby('REP')[target].mean().tolist()
ministral_df_avg_rep = ministral_df.groupby('REP')[target].mean().tolist()
qwen_df_avg_rep = qwen_df.groupby('REP')[target].mean().tolist()

#perform Kruskal-Wallis Test 
res_llm = stats.kruskal(llama_df_avg_rep, ministral_df_avg_rep, qwen_df_avg_rep)
if res_llm.pvalue < a:
    print(f"Statistical difference between LLM groups with a p-value of {res_llm.pvalue}")

    import scikit_posthocs as sp
    res_dunn_llm = sp.posthoc_dunn([llama_df_avg_rep, ministral_df_avg_rep, qwen_df_avg_rep], p_adjust = 'bonferroni')
    
    if res_dunn_llm.loc[1,2] < a:
        print(f'LLAMA different from Mininstral with pvalue: {res_dunn_llm.loc[1,2]}')
    if res_dunn_llm.loc[1,3] < a:
        print(f'LLAMA different from Qwen2.5 with pvalue: {res_dunn_llm.loc[1,3]}')
    if res_dunn_llm.loc[2,3] < a:
        print(f'Ministral different from Qwen2.5  with pvalue: {res_dunn_llm.loc[2,3]}')









target = "CCS_narr"


print("======= Importance of Finetuning on llama 3-shot=======")
df_best = df[(df["LLM"] == "llama3_1") & (df["PTYPE"] == "fewshot")]
df_best = df_best.drop(columns=["LLM", "PTYPE", "REP"])

test = ranksums(df_best[df_best["FT"] == "ft"][target], df_best[df_best["FT"] == "no_ft"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")

print("======= Importance of Prompting =======")
df_prompt = df.drop(columns=["LLM", "FT", "REP"])
test = ranksums(df_prompt[df_prompt["PTYPE"] == "fewshot"][target], df_prompt[df_prompt["PTYPE"] == "zeroshot"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")



print("======= Importance of Finetuning =======")
df_ft = df.drop(columns=["LLM", "PTYPE", "REP"])
test = ranksums(df_ft[df_ft["FT"] == "ft"][target], df_ft[df_ft["FT"] == "no_ft"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")


print("======= Importance of LLM =======")

import scipy.stats as stats
#LLM impact

llama_df = df[df['LLM'] == 'llama3_1']
ministral_df = df[df['LLM'] == 'ministral']
qwen_df = df[df['LLM'] == 'qwen2_5']

llama_df_avg_rep = llama_df.groupby('REP')[target].mean().tolist()
ministral_df_avg_rep = ministral_df.groupby('REP')[target].mean().tolist()
qwen_df_avg_rep = qwen_df.groupby('REP')[target].mean().tolist()

#perform Kruskal-Wallis Test 
res_llm = stats.kruskal(llama_df_avg_rep, ministral_df_avg_rep, qwen_df_avg_rep)
if res_llm.pvalue < a:
    print(f"Statistical difference between LLM groups with a p-value of {res_llm.pvalue}")

    import scikit_posthocs as sp
    res_dunn_llm = sp.posthoc_dunn([llama_df_avg_rep, ministral_df_avg_rep, qwen_df_avg_rep], p_adjust = 'bonferroni')
    
    if res_dunn_llm.loc[1,2] < a:
        print(f'LLAMA different from Mininstral with pvalue: {res_dunn_llm.loc[1,2]}')
    if res_dunn_llm.loc[1,3] < a:
        print(f'LLAMA different from Qwen2.5 with pvalue: {res_dunn_llm.loc[1,3]}')
    if res_dunn_llm.loc[2,3] < a:
        print(f'Ministral different from Qwen2.5  with pvalue: {res_dunn_llm.loc[2,3]}')





target = "CCS_cross"


print("======= Importance of Finetuning on Qwen2.5 3-shot=======")
df_best = df[(df["LLM"] == "qwen2_5") & (df["PTYPE"] == "fewshot")]
df_best = df_best.drop(columns=["LLM", "PTYPE", "REP"])

test = ranksums(df_best[df_best["FT"] == "ft"][target], df_best[df_best["FT"] == "no_ft"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")

print("======= Importance of Prompting =======")
df_prompt = df.drop(columns=["LLM", "FT", "REP"])
test = ranksums(df_prompt[df_prompt["PTYPE"] == "fewshot"][target], df_prompt[df_prompt["PTYPE"] == "zeroshot"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")



print("======= Importance of Finetuning =======")
df_ft = df.drop(columns=["LLM", "PTYPE", "REP"])
test = ranksums(df_ft[df_ft["FT"] == "ft"][target], df_ft[df_ft["FT"] == "no_ft"][target])
print("======= {target} =======".format(target=target))
print("P-value:", test.pvalue)
if test.pvalue < a:
    print("Significant difference")
else:
    print("No significant difference")


print("======= Importance of LLM =======")

import scipy.stats as stats
#LLM impact

llama_df = df[df['LLM'] == 'llama3_1']
ministral_df = df[df['LLM'] == 'ministral']
qwen_df = df[df['LLM'] == 'qwen2_5']

llama_df_avg_rep = llama_df.groupby('REP')[target].mean().tolist()
ministral_df_avg_rep = ministral_df.groupby('REP')[target].mean().tolist()
qwen_df_avg_rep = qwen_df.groupby('REP')[target].mean().tolist()

#perform Kruskal-Wallis Test 
res_llm = stats.kruskal(llama_df_avg_rep, ministral_df_avg_rep, qwen_df_avg_rep)
if res_llm.pvalue < a:
    print(f"Statistical difference between LLM groups with a p-value of {res_llm.pvalue}")

    import scikit_posthocs as sp
    res_dunn_llm = sp.posthoc_dunn([llama_df_avg_rep, ministral_df_avg_rep, qwen_df_avg_rep], p_adjust = 'bonferroni')
    
    if res_dunn_llm.loc[1,2] < a:
        print(f'LLAMA different from Mininstral with pvalue: {res_dunn_llm.loc[1,2]}')
    if res_dunn_llm.loc[1,3] < a:
        print(f'LLAMA different from Qwen2.5 with pvalue: {res_dunn_llm.loc[1,3]}')
    if res_dunn_llm.loc[2,3] < a:
        print(f'Ministral different from Qwen2.5  with pvalue: {res_dunn_llm.loc[2,3]}')
