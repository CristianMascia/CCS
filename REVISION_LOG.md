# Revision Log — Methodological & Experimental Changelog (`revision` branch)

Questo documento traccia in modo incrementale **tutte le modifiche metodologiche, i bug risolti, i nuovi esperimenti e le tabelle/figure pronte per il manoscritto** da utilizzare nella nuova sottomissione del paper *"Assessing the Plausibility of Potential Aviation Hazards Using Causal Models"*.

> **Ambiente & Dipendenze:** L'ambiente locale `.venv` usa `python 3.11`, `dagma==1.1.1`, `dowhy==0.14` (aggiornata), `causal-learn==0.1.4.8`, `networkx==3.6.1`, `scipy==1.15.3`, `torch` (CUDA RTX 3050 Ti). **Nessun file delle librerie di terze parti è stato modificato:** con `dowhy==0.14` la compatibilità con `networkx 3.6` è nativa; l'unico quirk upstream rimasto (`max_num_samples > 0` su DataFrame pandas in `evaluate_causal_model`) è gestito lato nostro codice passando `max_num_samples=-1`.

---

## Stato di Avanzamento

| Punto | Area | Criticità Revisori Coperte | Stato | Commit |
| :---: | :--- | :--- | :---: | :---: |
| **1** | Preprocessing ASRS pulito, zero data leakage, gestione `None Reported` | R1.6, R3.4 (parte dati) | **Completato** | `80e456d` |
| **2** | Causal Tiers, stabilità DAGMA (sweep $\tau$, ablation, 20× bootstrap), benchmark algoritmi causal discovery | AE, R1.2, R1.4, R1.5, R2.5, R3.3 | **Completato** | `6c9caa1` |
| **3** | Formulazione $S_{\text{str}}$, baseline in-support vs `do(X=0)`, gestione CI epistemici | AE, R1.2, R1.3, R3.3, R3.4 (parte CI) | **Completato** | `a3bfbc1` |
| **4** | Componente narrativa $S_{\text{nar}}$ v2 da zero (zero-shot, `qwen3:4b`), fix bug `CCS.py:203`, fix 61% missing RQ3, validazione estrattore LLM | R2.3, R3.5 | **Completato** | `910aa2f` |
| **5** | Estensione validazione sintetica **RQ0 (sanity check)** + **RQ2** (rumore senza soglia 0.5, misspecificazione strutturale, discovery end-to-end) | R3.2 | **Completato** | `0632eae`, `fd4ac5e` |
| **6** | Rafforzamento **RQ3** su intero `ASRS_test` (`N=941`): 5 coorti (*near-valid* hard negatives), 4 baseline non-causali, ablation DAG/vincoli, monotonicità stratificata | R3.1, R1.5, R1.3, R3.4 | **Completato** | `081fd49` |
| **7** | Ricalcolo e analisi statistica corretta **RQ4** (`3×2×2` ART-ANOVA con blocco `REP`, Holm-Bonferroni, CI bootstrap 95%, stabilità ranking tra DAG, audit dati) | R3.6, R3.7, R1.5 | **Completato** *(su 240 scenari esistenti)* | `49bae00` |

---

## Punto 1 — Preprocessing ASRS, Tracciabilità e Zero Data Leakage

**File modificati/creati:**
- [code/preprocessing.py](code/preprocessing.py)
- [data/datasets/ASRS_train.csv](data/datasets/ASRS_train.csv), [data/datasets/ASRS_test.csv](data/datasets/ASRS_test.csv)
- [data/event_structure.json](data/event_structure.json)
- [data/datasets/preprocessing_report.json](data/datasets/preprocessing_report.json)

### Problemi risolti
1. **Bug di parsing tassonomico risolto:** Il vecchio script usava substring matching (`if sub_val in item`) senza verificare il prefisso di sottocategoria e senza normalizzazione di spazi/maiuscole. Ciò produceva **11 coppie di colonne binarie 100% duplicate** (collinearità perfetta nel modello causale) e faceva perdere le etichette ASRS più frequenti (es. `Published Material / Policy`, `Requested ATC Assistance / Clarification`, `CFTT / CFIT`, `Loss Of Aircraft Control`, `Returned To Departure Airport`). Ora il parsing usa matching esatto normalizzato (gestendo anche il `;` interno a `Conflict Ground Conflict; Critical/Less Severe`), con **0 colonne duplicate** e rango pieno (`165/165`).
2. **Eliminato il Data Leakage (R3.4):** Lo split 80/20 (`random_state=42`) viene ora eseguito **prima** del filtro di prevalenza minima (`< 1%`), che viene calcolato esclusivamente su `ASRS_train` e applicato ad `ASRS_test`.
3. **Tracciabilità completa della riduzione dei report (R3.4):** Documentati tutti i criteri di esclusione (3.930 report multi-aeromobile/multi-entità con colonne `.1` non vuote; 250 report con `Result` mancante; 42 report rimasti con soli `Result` ultra-rari `< 1%`).
4. **Gestione operativa di `Result.General.None Reported / Taken`:** I 566 report con `General None Reported / Taken` (che non co-occorrono mai con altri `Result`) vengono **mantenuti nel dataset** (`461` train, `105` test) rimuovendo la colonna residuale: fungono così da **esempi reali di non-occorrenza operativa** (tutti i 26 `Result.*` operativi = 0) per addestrare meglio le probabilità $P(Y_k = 1 \mid Pa(Y_k))$.

### Data Funnel e Nuova Tabella I (pronti per il paper)

| Fase del Funnel | # Eventi | Scartati | Note |
| :--- | ---: | ---: | :--- |
| Report grezzi (`ASRS_DBOnline.csv`) | 9.445 | — | 126 colonne originali |
| Filtro single-aircraft (48 colonne `.1` vuote) | 5.515 | −3.930 | Schema tabellare omogeneo a singolo aeromobile |
| Filtro `Narrative` e `Result` non vuoti | 5.265 | −250 | 0 senza `Narrative`, 250 senza `Result` |
| Split 80/20 *prima* della feature selection | 4.212 / 1.053 | 0 | Filtro `< 1%` solo su train: 314 → **175 feature** |
| Rimozione eventi con soli `Result` ultra-rari (`< 1%`) | **4.177 / 1.046** | −35 / −7 | **5.223 eventi finali** (incl. 566 `None Reported` negativi operativi) |

- **Feature binarie finali:** **175** (149 descrittori + 26 `Result.*` operativi; 165 escludendo `Primary Problem.*` dal DAG).
- **Media eventi per tipo di esito (multi-label, R1.6):** `455,115` (media `2,266` etichette `Result` attive per evento; `0` eventi con tutti i descrittori a 0).
- **Media variabili attive per evento:** `19,873` (`17,608` descrittori + `2,266` `Result`).

---

## Punto 2 — Causal Tiers, Diagnostica DAGMA e Benchmark di Algoritmi Causal Discovery

**Cartella sperimentale dedicata (separata da `code/`):** `experiments/causal_discovery/`
- [causal_tiers.py](experiments/causal_discovery/causal_tiers.py)
- [algorithms.py](experiments/causal_discovery/algorithms.py)
- [run_dagma_diagnostics.py](experiments/causal_discovery/run_dagma_diagnostics.py)
- [run_benchmark.py](experiments/causal_discovery/run_benchmark.py)

### Modifiche metodologiche chiave
1. **Stratificazione esplicita in 4 *Causal Tiers* (risolve AE, R1.2, R1.5, R3.3):**
   - **Tier 0 (80 nodi — Contesto operativo & pre-condizioni):** `Light`, `Weather Elements / Visibility`, `Flight Conditions`, `Airspace`, `Flight Plan`, `Route In Use`, `Flight Phase`, `Aircraft Operator`, `Mission`, `Function`, `Qualification`, `Cabin Activity`, `Maintenance Status.*`.
   - **Tier 1 (26 nodi — Guasti, fattori umani e contributivi):** `Problem`, `Human Factors`, `Contributing Factors / Situations`.
   - **Tier 2 (33 nodi — Anomalie occorse):** `Anomaly.*`.
   - **Tier 3 (26 nodi — Esiti operativi / Target):** `Result.*` (pozzi causali, nessun arco uscente).
   - **Esclusione di `Primary Problem` (10 nodi) dal DAG principale:** etichetta diagnostica post-hoc assegnata dall'analista ASRS; validata in ablation (includerla aggiunge 367 archi e peggiora il BIC da `-162.078` a `-166.749` a fronte di solo +0.01 AUROC).
   - **Regole di esclusione trasparenti (11.742 coppie vietate su 165 nodi):** vietati tutti gli archi retro-temporali ($\text{Tier}(u) > \text{Tier}(v)$), gli archi in uscita da `Result.*`, e gli archi intra-macro-categoria; **nessun arco forzato arbitrariamente** (`include_edges` rimosso, nel vecchio codice aveva anche un `return` mancante).
2. **Scoperta metodologica critica su DAGMA-Linear per dati binari sparsi:**
   - L'analisi statistica di `ASRS_train` rivela **88,56% di sparsità** (79,4% delle variabili ha prevalenza `< 15%`, mediana `6,1%`).
   - L'implementazione standard `DagmaLinear(loss_type="logistic")` (e `NOTEARS-Logistic`) **non include un termine di intercetta $b \in \mathbb{R}^d$** ($\sigma(XW)$ invece di $\sigma(XW + b)$). Su dati binari sparsi ciò forza l'ottimizzatore a trasformare il nodo più frequente (`Qualification.Flight Crew.Instrument`, prevalenza 68,6%) in un **hub artificiale con 135 archi uscenti** che funge da pseudo-intercetta!
   - Aggiungendo un vettore di intercetta libero $b \in \mathbb{R}^d$ (**`DAGMA-Linear+Bias`**) l'artefatto scompare completamente: le violazioni LMC crollano dal **22,11% → 15,61%**, l'AUROC sui 26 `Result` sale da **0,7481 → 0,8531**, l'F1 sale di **~9× (0,0283 → 0,2477)** e il BIC migliora di **+15.378 punti** in soli ~2 secondi su GPU.
3. **Bug silenzioso scoperto in `dagma==1.1.1`:** `DagmaLinear.fit` controlla `type(exclude_edges) is tuple` e omette `raise` davanti a `ValueError`, ignorando silenziosamente qualunque `list` di archi esclusi. Gestito correttamente passando `tuple` (CPU) o maschera binaria esatta (GPU).

### Risultati Diagnostica DAGMA (R1.4, R1.5, R2.5, R3.3)
- **Sweep soglia $\tau$ ([exp2a_threshold_sweep.csv](experiments/causal_discovery/outputs/dagma_diagnostics/exp2a_threshold_sweep.csv)):** $\tau=0.0001$ (vecchio paper) manteneva **6.412 archi** (max in-deg = 77, BIC = `-162.378`); $\tau=0.01$ elimina oltre 5.100 archi di rumore numerico scendendo a **1.281 archi** (max in-deg = 13, BIC = `-162.078`, KL = `0.00144`). Con `DAGMA-Linear+Bias` ($\lambda_1=0.005$), $\tau=0.2$ ottiene **1.005 archi** con `AUROC=0.8531`, `LMC%=15.61%`, `BIC=-146.700`.
- **Ablation vincoli ([exp2b_constraint_ablation.csv](experiments/causal_discovery/outputs/dagma_diagnostics/exp2b_constraint_ablation.csv), [exp2b_constraint_edge_diffs.csv](experiments/causal_discovery/outputs/dagma_diagnostics/exp2b_constraint_edge_diffs.csv)):**
  - `unconstrained`: 1.737 archi, **347 violazioni di Tier**, **161 intra-gruppo**, **11 archi uscenti da `Result`**.
  - `minimal_old`: 1.639 archi, ancora **352 violazioni di Tier** e **63 intra-gruppo**.
  - `tiered_no_pp`: 1.281 archi (**−583 rimossi, +127 aggiunti, 13 invertiti** vs unconstrained), **0 violazioni**, falsification `p = 0.0196` (non falsificato, migliore del 100% delle 50 permutazioni).
- **Bootstrap Stability 20×:**
  - `DAGMA-Linear` (senza bias, [exp2c_bootstrap_summary.json](experiments/causal_discovery/outputs/dagma_diagnostics/exp2c_bootstrap_summary.json)): `Edge F1 = 0.9473 ± 0.0165`, **97,7%** archi $\ge 80\%$ (`mean freq = 0.9834`).
  - **`DAGMA-Linear+Bias` (modello vincente, $\lambda_1=0.005, \tau=0.2$, [bootstrap_summary.json](experiments/causal_discovery/outputs/dagma_biased_diagnostics/bootstrap_summary.json)):** `Edge F1 vs full = 0.8645 ± 0.0051`, `Pairwise F1 = 0.8105`, **95,4%** archi $\ge 50\%$, **76,3%** archi $\ge 80\%$ (`mean freq = 0.8784`, 8,2s totali per 20 bootstrap).
- **Sottografo leggibile esportato (R2):** [subgraph_emergency_landing.pdf](experiments/causal_discovery/outputs/dagma_biased_diagnostics/subgraph_emergency_landing.pdf) / `.png` / `.gml` / `.json` (18 nodi, 51 archi attorno a `Landed In Emergency Condition` con pesi e frequenza bootstrap).

### Benchmark Multi-Algoritmo (`experiments/causal_discovery/outputs/benchmark/`)

Confronto unificato sullo stesso split (`ASRS_train`: 4.177 × 165 nodi senza `Primary Problem`, con vincoli *Causal Tiers*), valutato out-of-sample su `ASRS_test` (1.046 eventi) con meccanismi probabilistici standardizzati (`LogisticRegression` / `DoWhy-GCM`) e falsificazione LMC a 50 permutazioni. *(Nota: `GES` in `causal-learn` non scala entro 10 min su $d=165$; si usa il suo successore moderno scalabile **`BOSS`**.)*

| Algoritmo | Tempo (s) | Archi | Max Out | Res Reach | Test AUROC | Test Brier | Test F1 | Test LL (all) | CRPS (Res) | BIC (Train) | LMC Viol % | Falsif $p$ |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DAGMA-Linear+Bias** ($\lambda_1=0.005, \tau=0.2$) | **2,2** | 1.005 | 65 | **26/26** | **0,8531** | **0,05608** | **0,2477** | **−0,21024** | **0,06357** | **−146.700** | **15,61%** | **0,0196** |
| **DirectLiNGAM** ($\tau=0.05$) | 236,8 | 913 | 26 | 25/26 | 0,8233 | 0,05705 | 0,2292 | −0,21262 | 0,06596 | −147.396 | 16,56% | 0,0196 |
| **BOSS-BIC** *(successore GES)* | 69,0 | **412** | 21 | 25/26 | 0,7881 | 0,06081 | 0,1776 | −0,22326 | — | −152.737 | 18,14% | 0,0196 |
| **DAG-GNN** (binary BCE) | 12,4 | 181 | **11** | 25/26 | 0,7561 | 0,06407 | 0,1038 | −0,24730 | 0,06608 | −169.446 | 25,01% | 0,0196 |
| **DAGMA-MLP** (nonlinear, $\tau=0.05$) | 256,8 | 514 | 22 | 15/26 | 0,6736 | 0,06227 | 0,1735 | −0,22535 | 0,09687 | −155.612 | 19,46% | 0,0196 |
| **DAGMA-Linear** *(senza bias)* | 6,2 | 1.281 | 135 | 26/26 | 0,7481 | 0,06980 | 0,0283 | −0,22928 | 0,07366 | −162.078 | 22,11% | 0,0196 |
| **NOTEARS-Logistic** *(senza bias)* | 248,6 | 1.006 | 132 | 26/26 | 0,7366 | 0,06999 | 0,0283 | −0,23010 | 0,07351 | −161.622 | 22,37% | 0,0196 |

- **Consenso strutturale tra algoritmi ([pairwise_edge_f1.csv](experiments/causal_discovery/outputs/benchmark/pairwise_edge_f1.csv)):** `DAGMA-Linear` e `NOTEARS-Logistic` senza bias concordano tra loro (`Edge F1 = 0,875`) ma quasi **zero** con tutti gli algoritmi con intercetta (`0,027–0,056`), confermando l'artefatto del pseudo-hub da 135 archi. Con il bias, `DAGMA-Linear+Bias` ritrova forte consenso con `DirectLiNGAM` (`0,329`), `BOSS-BIC` (`0,270`), `DAGMA-MLP` (`0,213`) e `DAG-GNN` (`0,207`) e vince su **tutte** le metriche predittive, di calibrazione, di parsimonia (BIC) e di falsificazione LMC.
- **Output salvati:** [benchmark_summary.csv](experiments/causal_discovery/outputs/benchmark/benchmark_summary.csv), [pairwise_shd.csv](experiments/causal_discovery/outputs/benchmark/pairwise_shd.csv), [pairwise_edge_f1.csv](experiments/causal_discovery/outputs/benchmark/pairwise_edge_f1.csv), [benchmark_comparison.pdf](experiments/causal_discovery/outputs/benchmark/benchmark_comparison.pdf), e tutti i DAG in `experiments/causal_discovery/outputs/benchmark/graphs/`.

### Analisi Preliminari dei Dati (per giustificare la scelta dell'algoritmo nel paper)
Diagnostica eseguita su `ASRS_train` (4.177 × 165):
- **Tipo di variabili & Sparsità:** 100% binarie $\{0,1\}$, **88,56% di zeri**; prevalenza mediana `6,1%` (79,4% delle feature $< 15\%$, 44,2% $< 5\%$, max `68,6%` per `Qualification.Flight Crew.Instrument`). → Impone **loss logistica con intercetta libera $b$** (altrimenti l'algoritmo crea un hub artificiale sul nodo più frequente) oppure score discreti/centrati.
- **Rango e Collinearità:** Rango pieno `165/165` (0 colonne duplicate); 16 coppie con $|r|>0.7$, solo 1 con $|r|>0.9$ e 1 con $r<-0.5$.
- **Non-Gaussianità:** Skewness mediana `3,67`, excess kurtosis mediana `11,45` (max `99,43`). → Spiega la buona performance empirica di `DirectLiNGAM`, ma i dati binari violano l'assunzione teorica LiNGAM di rumore additivo continuo indipendente; perciò **`DAGMA-Linear+Bias` (logistic)** è la scelta sia **teoricamente più coerente** sia **empiricamente migliore** (con `BOSS-BIC` come seconda alternativa score-based ultra-parsimoniosa).

---

## Punto 3 — Formulazione di $S_{\text{str}}(e)$, Baseline In-Support e Gestione CI Epistemici

**Cartella sperimentale dedicata:** `experiments/ccs_formulation/`
- [ccs_variants.py](experiments/ccs_formulation/ccs_variants.py)
- [run_point3_experiments.py](experiments/ccs_formulation/run_point3_experiments.py)

### Modifiche metodologiche chiave (risolve AE, R1.2, R1.3, R3.3, R3.4)
1. **Sostituzione della baseline `all_zero` fuori supporto con baseline *in-support* (`nominal` e `marginal`):**
   - `all_zero` ($P(Y=1 \mid do(\mathbf{X}=\mathbf{0}))$): media sui 26 `Result.*` pari a `0,0145` (0/5.223 eventi nel supporto empirico).
   - **`nominal` (Profilo di volo nominale *in-support*, raccomandata):** fissa Tier 0 su un volo commerciale di routine (`VMC`, `Daylight`, `Air Carrier`, `Passenger`, `IFR`, `Cruise`, `Direct`, `Captain`, `Pilot Flying`, `ATP`, `Multiengine`, `Instrument`) e Tier 1–2 a `0` (assenza di guasti, fattori umani critici e anomalie); probabilità media di riferimento `0,0325`. Eguaglia le prestazioni di `all_zero` eliminando completamente l'estrapolazione fuori supporto.
   - **`marginal` / `marginal_norm` ($P_{\text{train}}(Y=1)$, media `0,0872`):** riferimento conservativo zero-parametri (*causal lift over historical base-rate*), azzera il `92,2%` dei target random per `LB <= 0`.
2. **Intervento stratificato congiuntivo (`tiered_chain_geom`):**
   - Intervenire solo sui genitori diretti di `Result` (`direct_all_ancestors`) non penalizza incoerenze interne tra contesto operativo e anomalie (es. `Cruise` + `Ground Strike`: `AUROC(Anomaly-Swap) = 0,825`); intervenire solo su Tier 0–1 (`root_propagated`) ignora le anomalie dichiarate nello scenario (`AUROC(Anomaly-Swap) = 0,500`).
   - La nuova formulazione congiuntiva **`tiered_chain_geom`** combina via media geometrica la consistenza dell'esito (Tier 3 dati Tier 0–2) e la consistenza delle anomalie intermedie (Tier 2 dati Tier 0–1):
     $$S_{\text{str}}^{\text{chain}}(e) = \sqrt{S_{\text{res}}(e) \cdot S_{\text{anom}}(e)}$$
     In questo modo **entrambi** gli anelli della catena causale devono essere coerenti per ottenere un punteggio alto.
3. **Intervalli di Confidenza (CI) epistemici tramite 25 modelli bootstrap su `ASRS_train` (R3.4):**
   - Nel vecchio codice `gcm.confidence_intervals` catturava solo il rumore Monte Carlo di un modello fisso. L'ensemble di 25 SCM bootstrap fittati su `ASRS_train` cattura la vera incertezza epistemica da campione finito (`mediana ampiezza CI al 95% = 0,129`).
   - L'analisi di sensibilità ([point3_ci_sensitivity.csv](experiments/ccs_formulation/outputs/point3_ci_sensitivity.csv)) dimostra che: (i) la regola `LB <= 0` da sola filtra già il `73,6%` dei target random (vs `11,1%` reali) ed è stabile su `CL ∈ {0.90, 0.95, 0.99}` (`AUROC = 0,969 / 0,969 / 0,965`); (ii) soglie `max_width` troppo strette (`0,05–0,10`) scartano il 68–85% dei target reali, mentre `max_width = 0,30` (scarta `1,7%`) o `∞` (`0%`) preserva piena discriminazione.

### Risultati Principali (`N = 150` per coorte su `ASRS_test`, [point3_ablation_matrix.csv](experiments/ccs_formulation/outputs/point3_ablation_matrix.csv))

| Intervention Scope | Baseline | AUROC vs Random | AUROC vs HardNeg (Result-Swap) | AUROC vs HardNeg (Anomaly-Swap) | Media 3 Benchmark | Zeroed LB (Real / Rand) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `direct_all_ancestors` | `all_zero` *(vecchia)* | 0,9458 | **0,9137** | 0,8204 | 0,8933 | 7,4% / 59,1% |
| `direct_all_ancestors` | `nominal` *(in-support)* | 0,9447 | 0,9087 | 0,8248 | 0,8927 | 11,1% / 73,6% |
| `direct_all_ancestors` | `marginal_norm` *(in-support)* | 0,9153 | 0,8728 | 0,8251 | 0,8711 | 24,3% / 92,2% |
| `root_propagated` | `nominal` | 0,9331 | 0,8829 | 0,5000 | 0,7720 | 14,5% / 68,7% |
| `tiered_chain` *(additiva)* | `nominal` | **0,9847** | 0,7976 | 0,9513 | 0,9112 | 11,1% / 73,6% |
| **`tiered_chain_geom`** *(congiuntiva)* | **`nominal` *(raccomandata)*** | **0,9688** | **0,8764** | **0,9530** | **0,9327** | **11,1% / 73,6%** |
| `tiered_chain_geom` | `marginal_norm` | 0,9249 | 0,8432 | 0,9133 | 0,8938 | 24,3% / 92,2% |
| `tiered_chain_geom` | `all_zero` | 0,9722 | 0,8810 | 0,9602 | 0,9378 | 7,4% / 59,1% |

- **Output salvati:** [baseline_diagnostics.csv](experiments/ccs_formulation/outputs/baseline_diagnostics.csv), [point3_ablation_matrix.csv](experiments/ccs_formulation/outputs/point3_ablation_matrix.csv), [point3_ci_sensitivity.csv](experiments/ccs_formulation/outputs/point3_ci_sensitivity.csv), [point3_ablation_plot.pdf](experiments/ccs_formulation/outputs/point3_ablation_plot.pdf), [point3_metadata.json](experiments/ccs_formulation/outputs/point3_metadata.json).

---

## Punto 4 — Rifacimento Completo della Pipeline Narrativa v2 ($S_{\text{nar}}$) e Combinazione `CCS`

**Cartella sperimentale dedicata:** `experiments/narrative_v2/`
- [step1_claim_extraction.py](experiments/narrative_v2/step1_claim_extraction.py)
- [prototype_grounder.py](experiments/narrative_v2/prototype_grounder.py)
- [pipeline.py](experiments/narrative_v2/pipeline.py)
- [run_point4_validation.py](experiments/narrative_v2/run_point4_validation.py)

> **Vincoli di progetto rispettati:** (i) Prompt **100% zero-shot senza alcun esempio** (zero few-shot, zero esempi tra parentesi); (ii) prima esecuzione su **modello locale compatto via Ollama (`qwen3:4b`, 2.5 GB, `think=False`, JSON Schema nativo)** come benchmark di base riproducibile, pronta per scalare a modelli più grandi nella fase finale.

### Bug critici della vecchia pipeline (`code/CCS.py`) diagnosticati e risolti
1. **Corruzione della colonna `CCS` in Tabella II (`code/CCS.py:203`):** `calculate_score_from_raw` chiamava `calculate_raw_cross_causal_consistency` invece di `calculate_raw_for_narrative`, combinando $S_{\text{str}}$ con la *cross-consistency* invece che con $S_{\text{nar}}$. Risolto in `pipeline.combine_ccs`, riportando `Cross-Consistency` come metrica diagnostica separata.
2. **61% di punteggi mancanti in RQ3 (`code/CCS.py:95-101`):** `extracted_vars.split(",")` non rimuoveva `[` `]` e apici `'`, rendendo invisibili i nodi estratti e facendo crollare la copertura al **39%** (`Entity P=0.450, R=0.126, F1=0.187`).
3. **Crash su denominatore zero (`code/CCS.py:158-162`):** con $|E_e|=0$, `FDR=None` causava `TypeError` in `1 - FDR`. Gestito formalmente: se $|E_e|=0$ (dopo il filtro intra-macro-categoria), $S_{\text{nar}}=\text{undefined}$ e Step 4 pone $\alpha(e)=0 \Rightarrow \text{CCS}(e)=S_{\text{str}}(e)$ senza crash né zeri spuri.
4. **Allucinazioni di archi da world-knowledge (`extraction_rels_report.toml`):** il vecchio prompt chiedeva di giudicare tutte le coppie $\binom{k}{2}$ con conoscenza generale, generando 42/45 archi spuri (es. `Light.Daylight -> Landing`).

### Architettura a 4 Step della Nuova Pipeline Narrativa v2
1. **Step 1 — Estrazione *Claim-First* di asserzioni causali esplicite:** l'LLM estrae solo relazioni causali *esplicitamente narrate* (`cause_phrase`, `effect_phrase`, `relation_type`, `evidence_quote`) tramite JSON Schema vincolato + verifica programmatica verbatim della citazione (`quote_verified`).
2. **Step 2 — *Prototype-Guided Grounding* senza data leakage:** un retriever `ASRSPrototypeRetriever` (TF-IDF + `LogisticRegression` L2 + keyword discriminative fittato **esclusivamente su `ASRS_train`**) propone i Top-8 nodi candidati (sui 165 del DAG) per ciascuna frase; una singola chiamata LLM zero-shot seleziona il nodo esatto o `"NONE"` (con guardrail `min_retriever_score=0.22` per evitare match forzati).
3. **Step 3 — Scoring $S_{\text{nar}}$ con filtro intra-macro e cammini limitati ($L \le 2$):** gli archi intra-macro-categoria (vietati per costruzione in $G_M$, es. `Problem -> Problem` o `Result -> Result`) sono esclusi come non-scorabili; confrontate tre varianti di $1 - \text{wFDR}$:
   - `s_nar_edge_legacy`: solo arco diretto ($L=1$ in $G_M$).
   - **`s_nar_path2` (puro DAG $G_M$):** arco diretto $L=1$ (`+1.0`) o catena mediata $L=2$ (`+0.70`, evitando la saturazione da chiusura transitiva sui grafi random); penalità $2\times$ per percorso inverso $L \le 2$ o archi uscenti da `Result` ($\text{Tier } 3 \to \text{Tier } < 3$).
   - **`s_nar_mech_backed` (raccomandata):** estende `s_nar_path2` aggiungendo supporto empirico a peso ridotto (`+0.50`) per coppie in ordine di Tier valido con associazione positiva statisticamente significativa su `ASRS_train` (test esatto di Fisher a una coda, $\text{lift} \ge 1.5$, $p < 0.01$; 2.268 coppie), compensando la soglia globale di sparsità $\tau=0.2$ di DAGMA sui collegamenti reali più rari.
4. **Step 4 — Combinazione `CCS v2` corretta:** $\text{CCS}(e) = (1 - \alpha(e)) S_{\text{str}}(e) + \alpha(e) S_{\text{nar}}(e)$ con $\alpha(e) = \min(N_e / N_{ev}, 0.5)$ se esistono archi validi, altrimenti $\alpha(e) = 0$.

### Risultati degli Studi di Validazione (`ASRS_test`, $N=40$, modello locale `qwen3:4b`)

#### Studio 1 — Qualità dell'Estrazione e del Grounding vs Legacy (R2.3, R3.5)

| Metrica | Vecchia Pipeline (`gpt-4o-mini`) | **Nuova Pipeline v2 (`qwen3:4b` locale, zero-shot)** |
| :--- | :---: | :---: |
| Copertura report con archi estratti (raw / cross-macro) | 39,0% *(61% missing)* | **92,5%** *(87,5% cross-macro)* |
| Verifica citazione verbatim (`quote_verified`) | N/A | **100,0%** |
| Nomi nodi invalidi / allucinati | frequenti (parsing rotto) | **0** |
| Media nodi / archi estratti per report | ~4–10 (42/45 spuri) | **5,70 nodi / 3,42 archi raw (2,95 cross-macro)** |
| Entity Precision (tutti 165 nodi / Tier 1–3) | 0,450 / — | **0,5939 / 0,6178** |
| Entity Recall (tutti 165 nodi / Tier 1–3) | 0,126 / — | **0,1588 / 0,2993** |
| **Entity F1 (tutti 165 nodi / Tier 1–3)** | 0,187 / — | **0,2413 / 0,3848 (>2× legacy)** |
| Cross-Consistency media (separata da $S_{\text{nar}}$) | *(mescolata in CCS)* | **0,5939** |

#### Studio 2 — Capacità Discriminativa Step 3 (`legacy` vs `path2` vs `mech_backed`)

| Variante $S_{\text{nar}}$ | Real vs Random (Media / AUROC / $p$) | Archi verso `Result` ($N=24$): Real vs Inverted (Media / AUROC / $p$) | Controlled Text-Inv ($N=12$) AUROC |
| :--- | :---: | :---: | :---: |
| `s_nar_edge_legacy` ($L=1$) | `0,1355` vs `0,0421` / **0,6396** ($p=0,038$) | `0,2965` vs `0,0451` / 0,6389 ($p=0,099$, n.s.) | 0,6007 |
| **`s_nar_path2`** ($L \le 2$, puro DAG) | `0,2570` vs `0,1483` / **0,6600** ($p=0,017$) | `0,4543` vs `0,1152` / **0,7066** ($p=0,014$) | 0,5799 |
| **`s_nar_mech_backed`** (raccomandata) | `0,2963` vs `0,1550` / **0,7107** ($p=0,0017$) | `0,4885` vs `0,1152` / **0,7465** ($p=0,0034$) | **0,6146** |

- **Diagnostica direzionale per confine di Tier (`qwen3:4b`, 137 archi estratti su 40 report reali):**
  - Confine `Tier 0–2 → Tier 3 (Result)`: **75,0% forward** (`36` in avanti vs `12` inversi) — forte segnale direzionale sugli esiti operativi.
  - Confine `Tier 1 ↔ Tier 2` (`Problem/HF/CF` ↔ `Anomaly`): **50,0% forward** (`13` vs `13`) — riflette sia aspetti co-occorrenti dello stesso guasto sia feedback reali (es. `Aircraft Equipment.Critical → Human Factors.Workload`).
  - Confine `Tier 0 ↔ Tier 1–3`: **37,5% forward** (`9` vs `15`) — es. un'anomalia in volo che innesca una fase di `Descent`/`Landing` (etichetta multi-label in ASRS).
  - *Nota metodologica sui 12 testi invertiti controllati (`Result -> Cause`):* nei 7/12 casi in cui il nodo `Result` è stato mappato correttamente, **6/7 hanno ottenuto `S_nar = 0.00` e 1/7 `0.20`** (es. `eval_idx=12`: reale `Lack of engine response -> aborted takeoff` passa da `s_nar_edge_legacy=0.00` a **`s_nar_path2=1.00`**, mentre il testo invertito *“The flight crew's rejected takeoff directly caused critical aircraft equipment failure...”* crolla a **`0.00`** a parità esatta di $S_{\text{str}}$!). Nei restanti 5/12 casi la frase `"flight cancellation and delay"` non ha agganciato `Result.General.Flight Cancelled / Delayed` per mismatch morfologico del TF-IDF a parole (`cancellation` ≠ `cancelled`) + prior di Tier sui candidati di causa — due miglioramenti immediati identificati (n-grammi di caratteri / dense embeddings + retrieval neutrale rispetto ai Tier) prima del passaggio a un modello LLM più grande.

#### Studio 3 — Stabilità dell'Estrattore LLM (R2.3, 6 report × 3 run, seed distinti `100, 101, 102`)

| Temperatura | Mean `std(S_nar path2)` | Mean `std(S_nar mech_backed)` | Pairwise Node Jaccard | Pairwise Edge Jaccard |
| :---: | :---: | :---: | :---: | :---: |
| **`T = 0.0`** *(raccomandata)* | **0,0000** | **0,0000** | **1,0000** | **1,0000** |
| `T = 0.3` *(stocastica)* | 0,2446 *(mediana 0,2145)* | 0,2532 *(mediana 0,2244)* | 0,5175 | 0,2865 |

→ Conferma quantitativamente la raccomandazione di fissare **`T = 0.0`** in produzione (riproducibilità deterministica al 100%, evitando la varianza stocastica significativa osservata già a `T = 0.3` su un 4B).

#### Studio 4 — Combinazione End-to-End `CCS v2` ($N=40$, `tiered_chain_geom + nominal` + $S_{\text{nar}}$)

| Modello | AUROC Real vs Random | AUROC Real vs Result-Swap | AUROC Real vs Ctrl Inv-Story ($N=12$) | Fallback a $S_{\text{str}}$ |
| :--- | :---: | :---: | :---: | :---: |
| Solo $S_{\text{str}}$ (`tiered_chain_geom + nominal`) | 0,9850 | 0,9131 | 0,5000 *(cieco per costruzione)* | — |
| `CCS v2` (`S_nar = path2`) | 0,9584 ($p=1.7\cdot 10^{-12}$) | 0,8688 ($p=1.4\cdot 10^{-8}$) | 0,5000 *(41,7% in calo)* | 5/40 (12,5%) |
| **`CCS v2` (`S_nar = mech_backed`)** | **0,9622** ($p=1.1\cdot 10^{-12}$) | **0,8781** ($p=5.8\cdot 10^{-9}$) | **0,5208** *(50,0% in calo, drop medio +0,0101)* | 5/40 (12,5%) |

- **Output salvati:** [point4_summary.json](experiments/narrative_v2/outputs/point4_validation/point4_summary.json), [real_40_extractions.json](experiments/narrative_v2/outputs/point4_validation/real_40_extractions.json), [controlled_text_inverted_12.json](experiments/narrative_v2/outputs/point4_validation/controlled_text_inverted_12.json), [stability_study_v2.json](experiments/narrative_v2/outputs/point4_validation/stability_study_v2.json), [qualitative_examples.json](experiments/narrative_v2/outputs/point4_validation/qualitative_examples.json), [point4_narrative_validation.pdf](experiments/narrative_v2/outputs/point4_validation/point4_narrative_validation.pdf) / `.png`.

---

## Punto 5 — Validazione Sintetica: RQ0 (Sanity Check) e RQ2 (Stress-Test Probabilistico e Strutturale)

**Cartella sperimentale dedicata (separata da `results/rq1_rq2/`):** `experiments/synthetic_rq0_rq2/`
- [synthetic_domain.py](experiments/synthetic_rq0_rq2/synthetic_domain.py)
- [run_rq0_rq2.py](experiments/synthetic_rq0_rq2/run_rq0_rq2.py)

### Modifiche metodologiche chiave (risolve R3.2)
1. **Riposizionamento dell'ex RQ1 come `RQ0` (Sanity / Construction Check) con formulazione v2 completa:** dominio sintetico a 35 nodi su 4 *Causal Tiers* (`C0–C5` contesto nominale/avverso, `F0–F13` guasti/cause, `A0–A9` anomalie intermedie, `R0–R4` esiti; 5 repliche indipendenti × 120 scenari/coorte = 600 scenari per coorte), che permette una vera baseline *in-support* `nominal` (`C0..C2=1`, resto `0`), e valuta **separatamente $S_{\text{str}}$, $S_{\text{nar}}$ e `CCS`** su 5 coorti (`Valid`, `Invalid_Random`, `Invalid_ResultSwap`, `Invalid_AnomalySwap`, `Invalid_NarrativeInverted`).
2. **Eliminazione dell'artefatto soglia `0.5` e del `fake fit` in `RQ2a`:** sostituito il vecchio `ANDModel` con rumore di canale simmetrico continuo $\eta \in \{0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30\}$ (*bit-flip* reale attivo per qualunque $\eta > 0$, con $\eta=0.0$ come ancora ideale) e stima reale di `FastBinarySCM` su campioni finiti $N \in \{500, 2000, 5000\}$ vs Oracolo.
3. **Stress-test di misspecificazione strutturale (`RQ2b`, ancorato a `0%` = DAG ideale, $\eta=0.05, N=3000$):** rimozione archi (FN), aggiunta archi spuri (FP), inversione archi (preservando DAG), confounder non osservati (rimozione di 1–4 cause condivise Tier 1).
4. **Discovery causale end-to-end sul sintetico (`RQ2c`):** confronto diretto tra `Oracle DAG`, `DAGMA-Linear+Bias` (v2) e `DAGMA-Linear` senza bias (legacy) sugli stessi dati sintetici osservati ($N=3000$).

### Risultati Principali

#### RQ0 — Sanity Check Ideale ($\eta=0$, DAG & SCM Oracolari, [rq0_sanity_check.csv](experiments/synthetic_rq0_rq2/outputs/rq0_sanity_check.csv))

| Scope $S_{\text{str}}$ | Baseline | $S_{\text{nar}}$ | $S_{\text{str}}$ (Valid / RSwap / ASwap) | AUROC $S_{\text{str}}$ (ASwap) | $S_{\text{nar}}$ (Valid / Inv) | AUROC `CCS` (Rand / RSwap / ASwap / NarInv) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `direct_all_ancestors` | `nominal` | `legacy` ($L=1$) | `1,000 / 0,005 / 0,380` | 0,8100 | `0,836 / 0,000` | `1,000 / 0,997 / 0,792 / 1,000` |
| **`tiered_chain_geom`** | **`nominal`** | **`path2`** ($L \le 2$) | **`1,000 / 0,005 / 0,001`** | **1,0000** | **`1,000 / 0,000`** | **`1,000 / 0,998 / 1,000 / 1,000`** |
| `tiered_chain_geom` | `marginal_norm` | `path2` | `1,000 / 0,005 / 0,001` | 1,0000 | `1,000 / 0,000` | `1,000 / 0,998 / 1,000 / 1,000` |
| `tiered_chain_geom` | `all_zero` | `path2` | `1,000 / 0,005 / 0,001` | 1,0000 | `1,000 / 0,000` | `1,000 / 0,998 / 1,000 / 1,000` |

→ In condizioni ideali `tiered_chain_geom + nominal + path2` raggiunge la separazione ottimale su **tutte** le classi negative contemporaneamente (risolvendo sia la cecità di `direct_all_ancestors` su `AnomalySwap` [`0,810 → 1,000`], sia la penalità di `legacy` sui cammini mediati `L=2` [`0,836 → 1,000`], sia la cecità di $S_{\text{str}}$ su `NarrativeInverted` [`0,500 → 1,000`]).

#### RQ2a — Rumore Probabilistico Reale senza soglia `0.5` ([rq2a_probabilistic_noise.csv](experiments/synthetic_rq0_rq2/outputs/rq2a_probabilistic_noise.csv))
- Il punteggio $S_{\text{str}}$ sui casi validi attenua **immediatamente e linearmente** fin da $\eta > 0$ (nessun plateau artificiale):
  - **Oracolo:** $\eta=0.00 \to \mathbf{1,000}$, $\eta=0.10 \to 0,800$, $\eta=0.20 \to 0,600$, $\eta=0.30 \to 0,400$ (legge esatta $1 - 2\eta$).
  - **Modello fittato da campioni finiti:** a $\eta=0.00$, $N=500 \to 0,833$, $N=2000 \to 0,901$, $N=5000 \to 0,919$; a $\eta=0.30$, scende a `0,210–0,235`, pur mantenendo il ranking AUROC `> 0,986` quando il DAG è corretto.

#### RQ2b — Misspecificazione Strutturale del DAG ([rq2b_structural_misspecification.csv](experiments/synthetic_rq0_rq2/outputs/rq2b_structural_misspecification.csv))

| Tipo di Misspecificazione | Livello 0 *(Ideale)* → Livello Max | SHD (0 → max) | $S_{\text{str}}$ AUROC (RSwap) | $S_{\text{nar}}$ AUROC (NarInv) | `CCS` AUROC (RSwap / NarInv) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Edge Deletion** (FN) | `0% → 50%` archi rimossi | `0 → 24` | `0,998 → 0,730` | `1,000 → 0,917` | `0,998 → 0,607` / `1,000 → 0,728` |
| **Edge Addition** (FP) | `0% → +100%` archi spuri | `0 → 48` | **`0,998 → 0,998`** | **`1,000 → 1,000`** | **`0,998 → 0,997`** / **`1,000 → 0,999`** |
| **Edge Reversal** | `0% → 50%` archi invertiti | `0 → 24` | `0,998 → 0,737` | **`1,000 → 0,468`** | `0,998 → 0,624` / **`1,000 → 0,412`** |
| **Unobserved Confounders** | `0 → 4` cause Tier 1 nascoste | `0 → 14,6` | `0,998 → 0,833` | `1,000 → 1,000` | `0,998 → 0,732` / `1,000 → 0,791` |

→ **Scoperta chiave per il paper:** `CCS` è molto robusto agli **archi spuri moderati (FP)** (la regressione logistica azzera i pesi dei genitori indipendenti), ma è **altamente sensibile ad archi mancanti (FN), confounder latenti e soprattutto inversioni di archi** (dove $S_{\text{nar}}$ crolla a `0,468`). Ciò fornisce la giustificazione teorica ed empirica esatta della nostra scelta nel Punto 2 (*Causal Tiers* per impedire inversioni + `DAGMA-Linear+Bias` ad alto recall).

#### RQ2c — Discovery Causale End-to-End sul Sintetico ([rq2c_end_to_end_discovery.csv](experiments/synthetic_rq0_rq2/outputs/rq2c_end_to_end_discovery.csv))

| Sorgente DAG ($N=3000, \eta=0.05$) | Archi | Edge F1 | SHD | $S_{\text{str}}$ AUROC (RSwap / ASwap) | $S_{\text{nar}}$ AUROC (Rand / NarInv) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Oracle DAG** *(upper bound)* | 48,0 | 1,000 | 0,0 | `0,9984 / 1,0000` | `0,9992 / 1,0000` |
| **`DAGMA-Linear+Bias` (v2)** | **50,0** | **0,980** | **2,0** | **`0,9983 / 1,0000`** | **`0,9992 / 1,0000`** |
| `DAGMA-Linear` *(NoBias, legacy)* | 123,8 | 0,538 | 79,4 | `0,9955 / 0,9973` | `0,9938 / 1,0000` |

- **Output salvati:** [rq0_sanity_check.csv](experiments/synthetic_rq0_rq2/outputs/rq0_sanity_check.csv), [rq2a_probabilistic_noise.csv](experiments/synthetic_rq0_rq2/outputs/rq2a_probabilistic_noise.csv), [rq2b_structural_misspecification.csv](experiments/synthetic_rq0_rq2/outputs/rq2b_structural_misspecification.csv), [rq2c_end_to_end_discovery.csv](experiments/synthetic_rq0_rq2/outputs/rq2c_end_to_end_discovery.csv), [rq0_rq2_summary.json](experiments/synthetic_rq0_rq2/outputs/rq0_rq2_summary.json), [rq2_stress_tests.pdf](experiments/synthetic_rq0_rq2/outputs/rq2_stress_tests.pdf) / `.png`.

---

## Punto 6 — Rafforzamento Completo RQ3 su `ASRS_test` (`N = 941` eventi operativi)

**Cartella sperimentale dedicata (separata da `results/rq3/`):** `experiments/rq3_asrs/`
- [run_rq3_asrs.py](experiments/rq3_asrs/run_rq3_asrs.py)

### Parte A — Confronto Diretto: Vecchia CCS vs Nuova CCS v2 vs 4 Baseline Non-Causali (R3.1, R1.3)
Valutazione su **tutti i `941` eventi operativi di `ASRS_test`** (zero leakage, training esclusivamente su `ASRS_train`) contro 5 classi negative a difficoltà crescente ([rq3_partA_summary_table.csv](experiments/rq3_asrs/outputs/rq3_partA_summary_table.csv)):

| Metodo | Random | NearValid CrossMix | HardNeg AnomalySwap | HardNeg ResultSwap | HardNeg SingleCausalFlip | **Media AUROC (5 coorti)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Old_CCS` *(Legacy DAG NoBias + `all_zero` + `direct`)* | 0,7280 | 0,6504 | 0,5111 | 0,6715 | 0,5555 | **0,6233** |
| `Old_Formula_on_New_DAG` *(`DAGMA+Bias` + `all_zero` + `direct`)* | 0,9523 | 0,7013 | 0,8155 | 0,9252 | 0,7651 | **0,8319** |
| **`New_CCS_v2` (`DAGMA+Bias` + `nominal` + `tiered_geom`)** | **0,9627** | **0,9301** | **0,9519** | 0,8817 | **0,8316** | **0,9116** |
| `New_CCS_v2` *(`DAGMA+Bias` + `marginal_norm` + `tiered_geom`)* | 0,9197 | 0,8942 | 0,9108 | 0,8536 | 0,8066 | **0,8770** |
| `Corr_HGB_Lift` *(ML non-lineare, non-causale)* | 0,9409 | 0,7581 | 0,8590 | 0,9154 | 0,7737 | 0,8494 |
| `Corr_LogReg_Raw` *(regressione piatta, non-causale)* | 0,9633 | 0,7607 | 0,8264 | **0,9396** | 0,7504 | 0,8481 |
| `Corr_LogReg_Lift` *(regressione piatta normalizzata)* | 0,9292 | 0,7495 | 0,8227 | 0,9027 | 0,7476 | 0,8303 |
| `Corr_PMI` *(co-occorrenza associativa)* | 0,7035 | 0,7376 | 0,6254 | 0,8069 | 0,6094 | 0,6966 |

### Parte B — Ablation di Algoritmi e Vincoli di Dominio su RQ3 (R1.5, [rq3_partB_dag_ablation.csv](experiments/rq3_asrs/outputs/rq3_partB_dag_ablation.csv))

| Configurazione DAG (`tiered_chain_geom + nominal`) | Archi | Random | CrossMix | AnomalySwap | ResultSwap | SingleFlip | **Media AUROC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DAGMA-Linear+Bias (tiered)`** *(v2)* | 1.005 | **0,9627** | **0,9301** | 0,9519 | 0,8817 | **0,8316** | **0,9116** |
| `DirectLiNGAM (tiered)` | 913 | 0,9508 | 0,9101 | **0,9536** | **0,8914** | 0,8208 | 0,9053 |
| `BOSS-BIC (tiered)` | 412 | 0,9373 | 0,8820 | 0,9389 | 0,8433 | 0,8134 | 0,8830 |
| `DAGMA-Linear+Bias (minimal_old)` | 885 | 0,9337 | 0,8701 | 0,9193 | 0,8459 | 0,8036 | 0,8745 |
| `DAGMA-Linear+Bias (unconstrained)` | 1.056 | 0,8777 | 0,7736 | 0,8462 | 0,8102 | 0,7305 | 0,8076 |
| `DAGMA-Linear NoBias (tiered)` *(legacy)* | 1.281 | 0,7034 | 0,7263 | 0,6889 | 0,6095 | 0,6262 | 0,6709 |
| `DAGMA-Linear NoBias (unconstrained)` | 1.737 | 0,7324 | 0,6787 | 0,6942 | 0,6612 | 0,6040 | 0,6741 |

### Parte C — Studio di Monotonicità Stratificato (`N = 200` × 5 repliche, [rq3_partC_monotonicity_trends.csv](experiments/rq3_asrs/outputs/rq3_partC_monotonicity_trends.csv))

| Modello | Regime di Perturbazione | Score `p=0.0 → p=0.5` | Calo Relativo | Spearman $\rho$ (% eventi $< 0$) | Cliff's $\delta$ (`p=0` vs `p=0.5`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`New_CCS_v2`** | **Targeted Causal** *(Tier 1–2)* | `0,317 → 0,063` | **−80,3%** | **−0,773 (95,9%)** | **+0,804** |
| **`New_CCS_v2`** | Random All-Groups *(legacy)* | `0,317 → 0,113` | −64,3% | −0,733 (93,0%) | +0,685 |
| **`New_CCS_v2`** | **Irrelevant Metadata Control** *(Tier 0)* | `0,317 → 0,304` | **−4,3%** | −0,270 | **+0,044** *(invariante!)* |
| `Old_CCS` | Targeted Causal *(Tier 1–2)* | `0,055 → 0,037` | −32,4% | −0,199 (60,9%) | +0,034 |
| `Old_CCS` | Random All-Groups *(legacy)* | `0,055 → 0,034` | −37,1% | −0,148 (57,4%) | +0,025 |
| `Old_CCS` | Irrelevant Metadata Control *(Tier 0)* | `0,055 → 0,053` | −2,9% | −0,111 | −0,008 |

- **Output salvati:** [rq3_partA_summary_table.csv](experiments/rq3_asrs/outputs/rq3_partA_summary_table.csv), [rq3_partA_full_metrics.csv](experiments/rq3_asrs/outputs/rq3_partA_full_metrics.csv), [rq3_partB_dag_ablation.csv](experiments/rq3_asrs/outputs/rq3_partB_dag_ablation.csv), [rq3_partC_monotonicity_curves.csv](experiments/rq3_asrs/outputs/rq3_partC_monotonicity_curves.csv), [rq3_partC_monotonicity_trends.csv](experiments/rq3_asrs/outputs/rq3_partC_monotonicity_trends.csv), [rq3_summary.json](experiments/rq3_asrs/outputs/rq3_summary.json), [rq3_method_comparison.pdf](experiments/rq3_asrs/outputs/rq3_method_comparison.pdf) / `.png`, [rq3_monotonicity.pdf](experiments/rq3_asrs/outputs/rq3_monotonicity.pdf) / `.png`.

---

## Punto 7 — Ricalcolo e Analisi Statistica Fattoriale Corretta di RQ4 (`3 × 2 × 2`, $N = 240$)

**Cartella sperimentale dedicata (separata da `results/rq4/`):** `experiments/rq4_llm_eval/`
- [run_rq4_eval.py](experiments/rq4_llm_eval/run_rq4_eval.py) *(supporta anche `--run-nar-v2` per rilanciare l'estrazione narrativa v2 sui 240 scenari o sui futuri scenari rigenerati)*

### Scoperte critiche dall'audit dei vecchi dati RQ4
1. **Distorsione quantificata del bug `code/CCS.py:203`:** sostituendo `CCS_cross` con il vero `S_nar` nella vecchia formula, `qwen2_5 | fewshot | no_ft` crolla da `0,202` (`LegBuggy`, gonfiato da `Cross=0,534`) a **`0,078`** (`LegFixed`, −0,124!). Il bug distorceva il ranking favorendo i modelli con alta *cross-consistency* lessicale ma bassa consistenza causale.
2. **Duplicazione silenziosa di tutti i 60 file `ft/zeroshot` nei dati generati originali:** in `data/events/llm_generations/ft/zeroshot/`, **60/60 file (20/20 per `llama3_1`, `ministral`, `qwen2_5`) sono copie byte-per-byte identiche a `no_ft/zeroshot`** (stesso testo e stessa struttura, mentre i `fewshot` sono distinti). Questa scoperta motiva direttamente la rigenerazione completa di RQ4 pianificata nel Backlog.
3. **Allineamento schema:** 136/165 nodi del DAG pulito del Punto 1 mappano esattamente sui 240 scenari esistenti (`233/240` con almeno un `Result.*` operativo attivo; 29 colonne recuperate nel Punto 1 non erano presenti nel vecchio prompt di generazione).

### Nuova Tabella II (`N = 240`, 12 configurazioni, CI Bootstrap 95%, [rq4_table2_v2.csv](experiments/rq4_llm_eval/outputs/rq4_table2_v2.csv))

| LLM | Prompt | FT | $S_{\text{str}}$ v2 `[95% Boot CI]` | $S_{\text{nar}}$ | Cross *(separata)* | **`CCS v2` *(Eq. 9–10 corretta)*** | Legacy Buggy → Fixed |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama3_1`** | `fewshot` | `ft` | **0,276** `[0,208, 0,343]` | **0,348** | 0,506 | **0,281** | 0,319 → 0,281 |
| `llama3_1` | `fewshot` | `no_ft` | 0,239 `[0,168, 0,312]` | 0,259 | 0,422 | 0,241 | 0,238 → 0,205 |
| `llama3_1` | `zeroshot` | `ft` / `no_ft` | 0,264 `[0,197, 0,325]` | 0,237 / 0,240 | 0,355 / 0,343 | 0,255 / 0,257 | 0,133 → 0,091 / 0,097 |
| `ministral` | `fewshot` | `no_ft` | 0,214 `[0,142, 0,296]` | 0,225 | 0,450 | 0,212 | 0,204 → 0,136 |
| `ministral` | `fewshot` | `ft` | 0,178 `[0,127, 0,237]` | 0,208 | 0,475 | 0,187 | 0,171 → 0,097 |
| `ministral` | `zeroshot` | `ft` / `no_ft` | 0,207 `[0,140, 0,276]` | 0,182 / 0,185 | 0,392 / 0,441 | 0,203 / 0,201 | 0,139 / 0,149 → 0,070 / 0,068 |
| `qwen2_5` | `fewshot` | `ft` | 0,127 `[0,068, 0,188]` | 0,188 | 0,518 | 0,140 | 0,177 → 0,079 |
| `qwen2_5` | `fewshot` | `no_ft` | 0,120 `[0,055, 0,197]` | 0,162 | 0,534 | 0,132 | 0,202 → 0,078 |
| `qwen2_5` | `zeroshot` | `ft` / `no_ft` | 0,083 `[0,050, 0,119]` | 0,157 / 0,157 | 0,462 / 0,425 | 0,106 / 0,107 | 0,154 / 0,143 → 0,053 / 0,054 |

### Analisi Statistica `3 × 2 × 2` ART-ANOVA (con blocco `REP` e Holm-Bonferroni, R3.6)
- **Fattore significativo dominante (`CCS_v2`, [rq4_art_anova_3x2x2.csv](experiments/rq4_llm_eval/outputs/rq4_art_anova_3x2x2.csv)):** **`LLM`** ($F(2,209) = 9.178$, $p_{\text{Holm}} = 0.0011$, $\eta^2_p = 0.0807$); analogo su `S_str_v2` ($F = 7.612$, $p_{\text{Holm}} = 0.0045$, $\eta^2_p = 0.0679$). `Prompting`, `FT` e interazioni non raggiungono significatività globale sui 240 scenari esistenti (anche a causa della duplicazione `ft/zeroshot`).
- **Post-hoc appaiati su blocco `REP` (Wilcoxon + Holm-Bonferroni + Cliff's $\delta$, [rq4_paired_posthocs.csv](experiments/rq4_llm_eval/outputs/rq4_paired_posthocs.csv)):** su `CCS_v2` tutti e 3 i modelli sono separati in modo significativo:
  - `Llama-3.1-8B > Ministral-8B`: $\Delta = +0,058$, Cliff's $\delta = +0,450$, $p_{\text{Holm}} = 0,030$;
  - `Llama-3.1-8B > Qwen2.5-7B`: $\Delta = +0,137$, Cliff's $\delta = +0,810$, $p_{\text{Holm}} = 4.0\cdot 10^{-5}$;
  - `Ministral-8B > Qwen2.5-7B`: $\Delta = +0,080$, Cliff's $\delta = +0,725$, $p_{\text{Holm}} = 4.2\cdot 10^{-4}$.

### Stabilità del Ranking RQ4 tra Algoritmi e Vincoli del DAG (R1.5, [rq4_dag_ranking_stability.csv](experiments/rq4_llm_eval/outputs/rq4_dag_ranking_stability.csv))
- Tra tutti e tre i DAG con *Causal Tiers*, il ranking delle 12 configurazioni è **altamente coerente**:
  - `DAGMA+Bias (tiered)` vs **`DirectLiNGAM (tiered)`**: **Spearman $\rho = 0,9717$ ($p = 1.4\cdot 10^{-7}$)**, Kendall $\tau = 0,9048$;
  - `DAGMA+Bias (tiered)` vs **`BOSS-BIC (tiered)`**: **Spearman $\rho = 0,9435$ ($p = 4.1\cdot 10^{-6}$)**, Kendall $\tau = 0,8730$ (stesso Top-1 `llama3_1_fewshot_ft`).
- Al contrario, rimuovendo i *Causal Tiers* (`unconstrained`: $\rho = 0,463, p = 0,13$) o usando il vecchio `Old_CCS (NoBias)` ($\rho = 0,300, p = 0,34$), il ranking diventa instabile.

- **Output salvati:** [rq4_240_scores_v2.csv](experiments/rq4_llm_eval/outputs/rq4_240_scores_v2.csv), [rq4_table2_v2.csv](experiments/rq4_llm_eval/outputs/rq4_table2_v2.csv), [rq4_art_anova_3x2x2.csv](experiments/rq4_llm_eval/outputs/rq4_art_anova_3x2x2.csv), [rq4_paired_posthocs.csv](experiments/rq4_llm_eval/outputs/rq4_paired_posthocs.csv), [rq4_dag_ranking_stability.csv](experiments/rq4_llm_eval/outputs/rq4_dag_ranking_stability.csv), [rq4_summary.json](experiments/rq4_llm_eval/outputs/rq4_summary.json), [rq4_factorial_comparison.pdf](experiments/rq4_llm_eval/outputs/rq4_factorial_comparison.pdf) / `.png`.

---

## Backlog / TODO Futuri (richiesti dall'utente)

- [ ] **Raffinamento del modello causale ASRS con un LLM di frontiera** (revisione/validazione guidata da LLM di frontiera sugli archi appresi da `DAGMA-Linear+Bias` — rimozione di archi implausibili, verifica direzioni intra-tier, confronto ablation `DAGMA-Linear+Bias` puro vs *LLM-refined DAG*).
- [ ] **Upgrade della Pipeline Narrativa v2 (Punto 4)** con un modello LLM più performante (`qwen3` 27B/32B o LLM di frontiera) + retrieval con char n-gram / dense embeddings neutrale rispetto ai Tier (per eliminare il mismatch morfologico osservato su `cancellation/cancelled`).
- [ ] **Esecuzione su GPU della nuova pipeline di generazione e fine-tuning RQ4 v2** *(codice già preparato e verificato con `--dry-run` in [experiments/rq4_generation_v2/](experiments/rq4_generation_v2/))*: risolvere i 3 bug critici del vecchio codice (LoRA bypass `model=llm` al posto di `model="adapter"`, tuple `(system, user)` stringificate + 3-shot fisso in `FT_fewshot_ds`, schema obsoleto senza i 29 campi del Punto 1), eseguire [build_ft_datasets.py](experiments/rq4_generation_v2/build_ft_datasets.py) → [finetune_lora.py](experiments/rq4_generation_v2/finetune_lora.py) → [generate_events.py](experiments/rq4_generation_v2/generate_events.py) su macchina GPU 24+ GB, e rilanciare [run_rq4_eval.py](experiments/rq4_llm_eval/run_rq4_eval.py) con `--run-nar-v2` sui nuovi 240 scenari.
