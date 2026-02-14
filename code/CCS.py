from openai import OpenAI
import networkx as nx
import dowhy.gcm as gcm
from string import Template
from openai import OpenAI
from utils import read_prompt_template
from itertools import combinations
import os

path_ext_entity_template = os.path.abspath("./../data/prompts/extraction_variable_report.toml")
path_ext_rels_template = os.path.abspath("./../data/prompts/extraction_rels_report.toml")


class CausalConsistency:
    @staticmethod
    def calculate_raw_for_combinatorial(
        causal_model,
        event,
        target_prefix,
        num_intervention_samples=1000,
        num_bootstrap_resamples=20,
        num_jobs=20,
        confidence_level=0.95,
    ):
        cvar = []
        non_causal = []
        targets = []

        for c, val in event.items():
            if str(val) == "1":
                if str(c).startswith(target_prefix):
                    targets.append(c)
                else:
                    cvar.append(c)
            else:
                non_causal.append(c)

        if not targets:
            return None

        aces = []
        for target in targets:
            ncvar = [c for c in cvar if nx.has_path(causal_model.graph, c, target)]
            noncausal_var = [c for c in non_causal if nx.has_path(causal_model.graph, c, target)]
            all_vars = ncvar + noncausal_var

            if len(ncvar) == 0:
                continue
            else:
                ace_val, ci = gcm.confidence_intervals(
                    lambda: gcm.average_causal_effect(
                        causal_model,
                        target,
                        interventions_alternative={
                            var: (lambda x, v=var: "1" if v in cvar else "0") for var in all_vars if var != target
                        },
                        interventions_reference={
                            var: (lambda x, v=var: "0" if v in cvar else "0") for var in all_vars if var != target
                        },
                        num_samples_to_draw=num_intervention_samples,
                    ),
                    n_jobs=num_jobs,
                    num_bootstrap_resamples=num_bootstrap_resamples,
                    confidence_level=confidence_level,
                )
                aces.append((target, float(ace_val[0]), float(ci[0][0]), float(ci[0][1])))
        return aces

    @staticmethod
    def extract_causal_graph_from_narrative(cm, narrative, api_key=None):
        client = OpenAI(api_key=api_key)

        cg_out = nx.DiGraph()
        variables = list(cm.graph.nodes())
        system_narr, user_narr = read_prompt_template(path_ext_entity_template)

        user_narr = Template(user_narr).substitute(report=narrative, variables="[" + ", ".join(variables) + "]")

        extracted_vars = (
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_narr},
                    {"role": "user", "content": user_narr},
                ],
            )
            .choices[0]
            .message.content.strip()
        )

        if not (extracted_vars.startswith("[") and extracted_vars.endswith("]")):
            print("Response format not recognized in extraction entities.")
            return None

        extracted_vars = extracted_vars.split(",")
        parsed_vars = []
        for ev in extracted_vars:
            for v in variables:
                if ev.lower().strip() == v.lower().strip():
                    parsed_vars.append(v)
                    break
        if len(parsed_vars) < 2:
            print(f"Not enough vars extracted from narrative. NUM: {len(parsed_vars)}")
            return None

        couples = list(combinations(parsed_vars, 2))
        print("Number of variable couples to evaluate:", len(couples))
        system_rel, user_rel = read_prompt_template(path_ext_rels_template)

        for a, b in couples:
            prompt = Template(user_rel).substitute(A=a, B=b, report=narrative)
            response = (
                client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_rel},
                        {"role": "user", "content": prompt},
                    ],
                )
                .choices[0]
                .message.content.strip()
            )
            if "the answer is:" in response.lower():
                relation = int(response.lower().split("the answer is:")[-1].strip())
                if relation == 1:
                    cg_out.add_edge(a, b)
                elif relation == 2:
                    cg_out.add_edge(b, a)
        return cg_out

    @staticmethod
    def calculate_raw_for_narrative(cm, narrative=None, cg_narrative=None, api_key=None):
        if cg_narrative is None:
            if narrative is None:
                print("Narrative must be provided if cg_narrative is not given.")
                return None
            cg_narrative = CausalConsistency.extract_causal_graph_from_narrative(
                cm, narrative=narrative, api_key=api_key
            )

        n_correct = 0
        n_inverted = 0
        n_absent = 0
        tot_edges = 0
        for u, v in cg_narrative.edges():
            tot_edges += 1
            if cm.graph.has_edge(u, v):
                n_correct += 1
            elif cm.graph.has_edge(v, u):
                n_inverted += 1
            else:
                n_absent += 1

        if tot_edges != 0:
            if n_correct == tot_edges:
                FDR = 0.0
            else:
                FDR = (2 * n_inverted + n_absent) / (n_inverted + tot_edges)
        else:
            FDR = None

        return 1 - FDR, n_correct, n_inverted, n_absent, cg_narrative

    @staticmethod
    def calculate_raw_cross_causal_consistency(cm, event, cg_narrative=None, api_key=None):
        if cg_narrative is None:
            if "Narrative" in event:
                print("Narrative must be provided if cg_narrative is not given.")
                return None
            cg_narrative = CausalConsistency.extract_causal_graph_from_narrative(
                cm, narrative=event["Narrative"], api_key=api_key
            )

        num_correct = 0
        num_total = 0
        for n in cg_narrative.nodes():
            if int(event.get(n)) == 1:
                num_correct += 1
            num_total += 1
        score = 0.0
        if num_total > 0:
            score = num_correct / num_total

        return score, num_correct, num_total

    @staticmethod
    def calculate_score_comb_from_raw(aces):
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

    @staticmethod
    def calculate_score_from_raw(event, aces, cg_narrative=None, cm=None, api_key=None):

        score_comb = CausalConsistency.calculate_score_comb_from_raw(aces)
        score_narr, _, N_e = CausalConsistency.calculate_raw_cross_causal_consistency(cm, event, cg_narrative=cg_narrative, api_key=api_key)

        print(score_comb)
        print(score_narr)

        N_ev = 0
        for _, val in event.items():
            if str(val) == "1":
                N_ev += 1
        
        a = min(0.5, N_e / N_ev) 
        
        print(a, N_e, N_ev)

        return (1 - a) * score_comb + a * score_narr
