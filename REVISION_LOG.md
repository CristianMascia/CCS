# Revision Log — Methodological & Experimental Changelog (`revision` branch)

Questo documento traccia in modo incrementale **tutte le modifiche metodologiche, i bug risolti, i nuovi esperimenti e le tabelle/figure pronte per il manoscritto** da utilizzare nella nuova sottomissione del paper *"Assessing the Plausibility of Potential Aviation Hazards Using Causal Models"*.

> **Ambiente & Dipendenze:** L'ambiente locale `.venv` usa `python 3.11`, `dagma==1.1.1`, `dowhy==0.14` (aggiornata), `causal-learn==0.1.4.8`, `networkx==3.6.1`, `scipy==1.15.3`, `torch` (CUDA RTX 3050 Ti). **Nessun file delle librerie di terze parti è stato modificato:** con `dowhy==0.14` la compatibilità con `networkx 3.6` è nativa; l'unico quirk upstream rimasto (`max_num_samples > 0` su DataFrame pandas in `evaluate_causal_model`) è gestito lato nostro codice passando `max_num_samples=-1`.

---

## Stato di Avanzamento

| Punto | Area | Criticità Revisori Coperte | Stato | Commit |
| :---: | :--- | :--- | :---: | :---: |
| **1** | Preprocessing ASRS pulito, zero data leakage, gestione `None Reported` | R1.6, R3.4 (parte dati) | **Completato** | `80e456d` |
| **2** | Causal Tiers, stabilità DAGMA (sweep $\tau$, ablation, 20× bootstrap), benchmark algoritmi causal discovery | AE, R1.2, R1.4, R1.5, R2.5, R3.3 | **Completato** | `6c9caa1` |
| **3** | Formulazione $S_{\text{str}}$, baseline in-support vs `do(X=0)`, gestione CI epistemici | AE, R1.2, R1.3, R3.3, R3.4 (parte CI) | **Completato** | *(in corso)* |
| **4** | Componente narrativa $S_{\text{nar}}$, fix bug `CCS.py:203`, fix 61% missing RQ3, validazione estrattore LLM | R2.3, R3.5 | Da iniziare | — |
| **5** | Estensione validazione sintetica RQ1–RQ2 (misspecificazione strutturale + rumore senza soglia 0.5) | R3.2 | Da iniziare | — |
| **6** | Rafforzamento RQ3 (hard negatives *near-valid* + baseline correlazionale + monotonicità) | R3.1, R3.4 | Da iniziare | — |
| **7** | Ricalcolo e analisi statistica corretta RQ4 (`3×2×2`, $N=240$, pairing, test multipli, effect size) | R3.6 | Da iniziare | — |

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
