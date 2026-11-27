import json
import os
import re
from collections import OrderedDict

import pandas as pd
from sklearn.model_selection import train_test_split

os.chdir(os.path.dirname(os.path.abspath(__file__)))

PATH_DF_IN = "./../data/datasets/ASRS_DBOnline.csv"
PATH_DF_OUT_DIR = "./../data/datasets/"
PATH_EVENT_STRUCTURE = "./../data/event_structure.json"
PATH_REPORT_OUT = os.path.join(PATH_DF_OUT_DIR, "preprocessing_report.json")

MIN_PREVALENCE = 0.01  # Remove indicators where minority class < 1% in training set
TEST_SIZE = 0.2
RANDOM_STATE = 42


def norm(text: str) -> str:
    """Normalize ASRS text tokens for exact case/whitespace/slash-insensitive matching."""
    text = str(text).strip().lower()
    text = re.sub(r"\s*/\s*", " / ", text)
    text = re.sub(r"\s*-\s*", " - ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def split_asrs_cell(raw_value: str) -> list[str]:
    """Split semicolon-delimited ASRS multi-label cell while preserving known internal semicolons."""
    if pd.isna(raw_value):
        return []
    text = str(raw_value).strip()
    if not text:
        return []
    # ASRS encodes Ground Conflict severity with an internal semicolon:
    # e.g. "Conflict Ground Conflict; Critical" -> preserve as a single token.
    text = re.sub(
        r"Conflict Ground Conflict\s*;\s*(Critical|Less Severe)",
        r"Conflict Ground Conflict, \1",
        text,
        flags=re.IGNORECASE,
    )
    return [tok.strip() for tok in text.split(";") if tok.strip()]


# Flat exact-token categorical fields
FLAT_CATEGORIES = OrderedDict(
    {
        "Flight Conditions": ["VMC", "IMC", "Mixed", "Marginal"],
        "Weather Elements / Visibility": [
            "Cloudy",
            "Fog",
            "Hail",
            "Haze / Smoke",
            "Icing",
            "Rain",
            "Snow",
            "Thunderstorm",
            "Turbulence",
            "Windshear",
        ],
        "Work Environment Factor": [
            "Poor Lighting",
            "Glare",
            "Temperature - Extreme",
            "Excessive Humidity",
            "Excessive Wind (UAS)",
        ],
        "Light": ["Dawn", "Daylight", "Dusk", "Night"],
        "Aircraft Operator": [
            "Air Carrier",
            "Air Taxi",
            "Commercial Operator (UAS)",
            "Corporate",
            "Fractional",
            "FBO",
            "Government",
            "Military",
            "Personal",
            "Recreational / Hobbyist (UAS)",
        ],
        "Flight Plan": ["VFR", "IFR", "SVFR", "DVFR"],
        "Mission": [
            "Aerobatics",
            "Agriculture",
            "Ambulance",
            "Banner Tow",
            "Cargo / Freight / Delivery",
            "Communications (UAS)",
            "Passenger",
            "Photo Shoot / Video",
            "Surveying / Mapping (UAS)",
            "Ferry / Re-Positioning",
            "Personal",
            "Public Safety / Pursuit (UAS)",
            "Recreational / Hobbyist (UAS)",
            "Refueling",
            "Skydiving",
            "Tactical",
            "Search & Rescue",
            "Test Flight / Demonstration",
            "Traffic Watch",
            "Training",
            "Utility / Infrastructure",
        ],
        "Flight Phase": [
            "Taxi",
            "Parked",
            "Ground / Preflight (UAS)",
            "Takeoff / Launch",
            "Initial Climb",
            "Climb",
            "Cruise",
            "Hovering (UAS)",
            "Return to Home (UAS)",
            "Descent",
            "Initial Approach",
            "Final Approach",
            "Landing",
        ],
        "Route In Use": [
            "Direct",
            "Oceanic",
            "VFR Route",
            "Vectors",
            "Visual Approach",
            "None",
        ],
        "Cabin Lighting": ["High", "Medium", "Low", "Off"],
        "Problem": ["Design", "Failed", "Improperly Operated", "Malfunctioning"],
        "Cabin Activity": ["Boarding", "Deplaning", "Safety Related Duties", "Service"],
        "Maintenance Status.Maintenance Type": [
            "Scheduled Maintenance",
            "Unscheduled Maintenance",
        ],
        "Maintenance Status.Maintenance Items Involved": [
            "Inspection",
            "Installation",
            "Repair",
            "Testing",
            "Work Cards",
        ],
        "Human Factors": [
            "Communication Breakdown",
            "Confusion",
            "Distraction",
            "Fatigue",
            "Human-Machine Interface",
            "Physiological - Other",
            "Situational Awareness",
            "Time Pressure",
            "Training / Qualification",
            "Troubleshooting",
            "Workload",
        ],
        "Contributing Factors / Situations": [
            "Aircraft",
            "Airport",
            "Airspace Structure",
            "ATC Equipment / Nav Facility / Buildings",
            "Chart Or Publication",
            "Company Policy",
            "Equipment / Tooling",
            "Environment - Non Weather Related",
            "Human Factors",
            "Incorrect / Not Installed / Unavailable Part",
            "Logbook Entry",
            "Manuals",
            "MEL",
            "Procedure",
            "Software and Automation",
            "Staffing",
            "Weather",
        ],
        "Primary Problem": [
            "Aircraft",
            "Airport",
            "Airspace Structure",
            "ATC Equipment / Nav Facility / Buildings",
            "Chart Or Publication",
            "Company Policy",
            "Equipment / Tooling",
            "Environment - Non Weather Related",
            "Human Factors",
            "Incorrect / Not Installed / Unavailable Part",
            "Logbook Entry",
            "Manuals",
            "MEL",
            "Procedure",
            "Software and Automation",
            "Staffing",
            "Weather",
            "Ambiguous",
        ],
        # In ASRS CSV, Function tokens carry role names directly without group prefix.
        # Deduplicating roles here avoids creating identical columns for shared roles (e.g., Instructor, Trainee).
        "Function": [
            "Captain",
            "Check Pilot",
            "First Officer",
            "Flight Engineer / Second Officer",
            "Instructor",
            "Pilot Flying",
            "Pilot Not Flying",
            "Remote PIC (UAS)",
            "Person Manipulating Controls (UAS)",
            "Relief Pilot",
            "Single Pilot",
            "Trainee",
            "Visual Observer (UAS)",
            "Approach",
            "Coordinator",
            "Departure",
            "Enroute",
            "Flight Data / Clearance Delivery",
            "Flight Service",
            "Ground",
            "Handoff / Assist",
            "Local",
            "Oceanic",
            "Supervisor / CIC",
            "Traffic Management",
            "Inspector",
            "Lead Technician",
            "Parts / Stores Personnel",
            "Quality Assurance / Audit",
            "Technician",
            "Flight Attendant In Charge",
            "Flight Attendant (On Duty)",
            "Off Duty",
            "Dispatcher",
            "Airport Personnel",
            "FBO Personnel",
            "Gate Agent / CSR",
            "Ramp",
            "Vehicle Driver",
        ],
    }
)

# Binary Y/N maintenance status fields
MAINTENANCE_YN_COLUMNS = [
    "Maintenance Status.Maintenance Deferred",
    "Maintenance Status.Records Complete",
    "Maintenance Status.Released For Service",
    "Maintenance Status.Required / Correct Doc On Board",
]

# Prefix-matched categorical fields (ASRS appends facility codes like "Class E ZZZ")
PREFIX_CATEGORIES = OrderedDict(
    {
        "Airspace": [
            "Class A",
            "Class B",
            "Class C",
            "Class D",
            "Class E",
            "Class G",
            "Special Use",
            "TFR",
        ]
    }
)

# Hierarchical fields where ASRS CSV tokens include the subcategory prefix
HIERARCHICAL_CATEGORIES = OrderedDict(
    {
        "Anomaly": OrderedDict(
            {
                "Aircraft Equipment": ["Critical", "Less Severe"],
                "Airspace Violation": ["All Types"],
                "ATC Issue": ["All Types"],
                "Flight Deck / Cabin / Aircraft Event": [
                    "Illness / Injury",
                    "Passenger Electronic Device",
                    "Passenger Misconduct",
                    "Smoke / Fire / Fumes / Odor",
                ],
                "Conflict": [
                    "NMAC",
                    "Airborne Conflict",
                    "Ground Conflict, Critical",
                    "Ground Conflict, Less Severe",
                ],
                "Deviation - Altitude": [
                    "Crossing Restriction Not Met",
                    "Excursion From Assigned Altitude",
                    "Overshoot",
                    "Undershoot",
                ],
                "Deviation - Speed": ["All Types"],
                "Deviation - Track / Heading": ["All Types"],
                "Deviation / Discrepancy - Procedural": [
                    "Clearance",
                    "FAR",
                    "Hazardous Material Violation",
                    "Landing Without Clearance",
                    "Maintenance",
                    "MEL / CDL",
                    "Published Material / Policy",
                    "Security",
                    "Unauthorized Flight Operations (UAS)",
                    "Weight And Balance",
                ],
                "Ground Excursion": ["Ramp", "Runway", "Taxiway"],
                "Ground Incursion": ["Ramp", "Runway", "Taxiway"],
                "Ground Event / Encounter": [
                    "Aircraft",
                    "FOD",
                    "Fuel Issue",
                    "Gear Up Landing",
                    "Ground Equipment Issue",
                    "Ground Strike - Aircraft",
                    "Jet Blast",
                    "Loss Of Aircraft Control",
                    "Loss Of VLOS (UAS)",
                    "Object",
                    "Person / Animal / Bird",
                    "Vehicle",
                    "Weather / Turbulence",
                ],
                "Inflight Event / Encounter": [
                    "Aircraft",
                    "CFTT / CFIT",
                    "Fly Away (UAS)",
                    "Fuel Issue",
                    "Laser",
                    "Loss Of Aircraft Control",
                    "Object",
                    "Bird / Animal",
                    "Unstabilized Approach",
                    "VFR In IMC",
                    "Wake Vortex Encounter",
                    "Weather / Turbulence",
                ],
            }
        ),
        "Result": OrderedDict(
            {
                "General": [
                    "Evacuated",
                    "Flight Cancelled / Delayed",
                    "Maintenance Action",
                    "Physical Injury / Incapacitation",
                    "Police / Security Involved",
                    "Release Refused / Aircraft Not Accepted",
                    "Work Refused",
                    "None Reported / Taken",
                ],
                "Flight Crew": [
                    "Became Reoriented",
                    "Diverted",
                    "Executed Go Around / Missed Approach",
                    "Exited Penetrated Airspace",
                    "FLC Overrode Automation",
                    "FLC Complied With Automation / Advisory",
                    "Inflight Shutdown",
                    "Landed As Precaution",
                    "Landed In Emergency Condition",
                    "Overcame Equipment Problem",
                    "Regained Aircraft Control",
                    "Rejected Takeoff",
                    "Requested ATC Assistance / Clarification",
                    "Returned To Clearance",
                    "Returned To Departure Airport",
                    "Returned To Gate",
                    "Returned To Home (UAS)",
                    "Took Evasive Action",
                ],
                "Air Traffic Control": [
                    "Issued Advisory / Alert",
                    "Issued New Clearance",
                    "Provided Assistance",
                    "Separated Traffic",
                ],
                "Aircraft": [
                    "Aircraft Damaged",
                    "Automated Return To Home (UAS)",
                    "Automation Overrode Flight Crew",
                    "Equipment Problem Dissipated",
                    "Lost Link (UAS)",
                    "Lost / Unrecoverable (UAS)",
                ],
            }
        ),
        "Qualification": OrderedDict(
            {
                "Flight Crew": [
                    "Student",
                    "Sport / Recreational",
                    "Private",
                    "Commercial",
                    "Air Transport Pilot (ATP)",
                    "Remote Pilot (UAS)",
                    "Public Aircraft Operations (UAS)",
                    "Flight Instructor",
                    "Multiengine",
                    "Instrument",
                    "Flight Engineer",
                    "Rotorcraft",
                    "Lighter-Than-Air",
                    "Sea",
                    "Glider",
                ],
                "Air Traffic Control": ["Fully Certified", "Developmental"],
                "Maintenance": [
                    "Airframe",
                    "Powerplant",
                    "Apprentice",
                    "Avionics",
                    "Inspection Authority",
                    "Nondestructive Testing",
                    "Repairman",
                ],
                "Flight Attendant": ["Current"],
                "Dispatch": ["Dispatcher"],
            }
        ),
    }
)

# Canonical aliases for known ASRS CSV string variations -> exact output column name
HIERARCHICAL_ALIASES = {
    "Anomaly": {
        norm("Aircraft Equipment Problem Critical"): "Anomaly.Aircraft Equipment.Critical",
        norm("Aircraft Equipment Problem Less Severe"): "Anomaly.Aircraft Equipment.Less Severe",
    },
    "Result": {
        norm("Flight Crew Overrode Automation"): "Result.Flight Crew.FLC Overrode Automation",
        norm("Flight Crew FLC complied w / Automation / Advisory"): "Result.Flight Crew.FLC Complied With Automation / Advisory",
    },
    "Qualification": {},
}

FLAT_ALIASES = {
    "Contributing Factors / Situations": {
        norm("ATC Equip / Nav Facility / Buildings"): "Contributing Factors / Situations.ATC Equipment / Nav Facility / Buildings",
        norm("Procedure (inc. Airspace Authorization)"): "Contributing Factors / Situations.Procedure",
    },
    "Primary Problem": {
        norm("ATC Equip / Nav Facility / Buildings"): "Primary Problem.ATC Equipment / Nav Facility / Buildings",
    },
}


def build_lookup_tables():
    """Build exact normalized lookup dictionaries for flat and hierarchical taxonomies."""
    flat_lookup = {}
    all_feature_cols = []

    for col, vals in FLAT_CATEGORIES.items():
        lookup = {}
        for val in vals:
            out_col = f"{col}.{val}"
            all_feature_cols.append(out_col)
            lookup[norm(val)] = out_col
        for alias_norm, out_col in FLAT_ALIASES.get(col, {}).items():
            lookup[alias_norm] = out_col
        flat_lookup[col] = lookup

    for col in MAINTENANCE_YN_COLUMNS:
        all_feature_cols.append(f"{col}.Y")

    for col, vals in PREFIX_CATEGORIES.items():
        for val in vals:
            all_feature_cols.append(f"{col}.{val}")

    hier_lookup = {}
    for col, subcats in HIERARCHICAL_CATEGORIES.items():
        lookup = {}
        for sub_cat, sub_vals in subcats.items():
            for sub_val in sub_vals:
                out_col = f"{col}.{sub_cat}.{sub_val}"
                all_feature_cols.append(out_col)
                lookup[norm(f"{sub_cat} {sub_val}")] = out_col
        for alias_norm, out_col in HIERARCHICAL_ALIASES.get(col, {}).items():
            lookup[alias_norm] = out_col
        hier_lookup[col] = lookup

    return all_feature_cols, flat_lookup, hier_lookup


def build_event_structure(feature_cols: list[str]) -> OrderedDict:
    """Derive event_structure.json directly from the retained binary feature columns."""
    structure = OrderedDict()
    for col in feature_cols:
        if col.startswith("Maintenance Status."):
            parts = col.split(".")
            top = ".".join(parts[:2])
            rest = ".".join(parts[2:])
        else:
            top, rest = col.split(".", 1)
        structure.setdefault(top, []).append(rest)
    structure["Narrative"] = ""
    return structure


def compute_dataset_stats(df: pd.DataFrame) -> dict:
    feat_cols = [c for c in df.columns if c != "Narrative"]
    result_cols = [c for c in feat_cols if c.startswith("Result.")]
    non_result_cols = [c for c in feat_cols if not c.startswith("Result.")]
    res_counts = df[result_cols].sum(axis=0)
    res_per_event = df[result_cols].sum(axis=1)
    active_all = df[feat_cols].sum(axis=1)
    active_desc = df[non_result_cols].sum(axis=1)
    return {
        "n_events": int(len(df)),
        "n_features": int(len(feat_cols)),
        "n_descriptor_features": int(len(non_result_cols)),
        "n_accident_types": int(len(result_cols)),
        "mean_events_per_accident_type": round(float(res_counts.mean()), 3),
        "mean_accident_types_per_event": round(float(res_per_event.mean()), 3),
        "events_with_zero_results": int((res_per_event == 0).sum()),
        "mean_active_variables_per_event": round(float(active_all.mean()), 3),
        "mean_active_descriptors_per_event": round(float(active_desc.mean()), 3),
        "events_with_all_zero_descriptors": int((active_desc == 0).sum()),
    }


def main():
    df_raw = pd.read_csv(PATH_DF_IN, low_memory=False)
    n_raw = len(df_raw)
    n_raw_cols = len(df_raw.columns)

    # Step 1: Restrict to single-aircraft / single-entity reports (all ".1" duplicated columns empty)
    multi_entity_cols = [c for c in df_raw.columns if c.endswith(".1")]
    is_single_entity = df_raw[multi_entity_cols].apply(
        lambda col: col.isna() | (col.astype(str).str.strip() == "")
    ).all(axis=1)
    df_single = df_raw.loc[is_single_entity].copy().reset_index(drop=True)
    n_single = len(df_single)
    n_dropped_multi = n_raw - n_single

    # Step 2: Drop reports with missing Narrative or missing Result
    has_narrative = df_single["Narrative"].notna() & (df_single["Narrative"].astype(str).str.strip() != "")
    has_result = df_single["Result"].notna() & (df_single["Result"].astype(str).str.strip() != "")
    n_missing_narrative = int((~has_narrative).sum())
    n_missing_result = int((~has_result).sum())
    df_valid = df_single.loc[has_narrative & has_result].copy().reset_index(drop=True)
    n_valid = len(df_valid)

    # Step 3: Exact normalized taxonomy binarization
    all_feature_cols, flat_lookup, hier_lookup = build_lookup_tables()
    unmatched_tokens = {col: {} for col in list(FLAT_CATEGORIES.keys()) + list(HIERARCHICAL_CATEGORIES.keys())}

    records = []
    for _, row in df_valid.iterrows():
        rec = {col: 0 for col in all_feature_cols}

        # Flat exact-token columns
        for col, lookup in flat_lookup.items():
            for tok in split_asrs_cell(row.get(col, "")):
                t_norm = norm(tok)
                if t_norm in lookup:
                    rec[lookup[t_norm]] = 1
                else:
                    unmatched_tokens[col][tok] = unmatched_tokens[col].get(tok, 0) + 1

        # Binary Y/N maintenance status columns
        for col in MAINTENANCE_YN_COLUMNS:
            val = row.get(col, "")
            if not pd.isna(val) and str(val).strip().upper() == "Y":
                rec[f"{col}.Y"] = 1

        # Prefix-matched columns (Airspace)
        for col, vals in PREFIX_CATEGORIES.items():
            for tok in split_asrs_cell(row.get(col, "")):
                t_norm = norm(tok)
                for val in vals:
                    v_norm = norm(val)
                    if t_norm == v_norm or t_norm.startswith(v_norm + " "):
                        rec[f"{col}.{val}"] = 1

        # Hierarchical exact-token columns (Anomaly, Result, Qualification)
        for col, lookup in hier_lookup.items():
            for tok in split_asrs_cell(row.get(col, "")):
                t_norm = norm(tok)
                if t_norm in lookup:
                    rec[lookup[t_norm]] = 1
                else:
                    unmatched_tokens[col][tok] = unmatched_tokens[col].get(tok, 0) + 1

        rec["Narrative"] = str(row["Narrative"]).strip()
        records.append(rec)

    df_bin = pd.DataFrame(records, columns=all_feature_cols + ["Narrative"])
    n_binarized_features = len(all_feature_cols)

    # Step 4: Train/Test split BEFORE near-constant feature filtering (prevents data leakage)
    df_train_raw, df_test_raw = train_test_split(
        df_bin, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
    )
    df_train_raw = df_train_raw.reset_index(drop=True)
    df_test_raw = df_test_raw.reset_index(drop=True)

    # Step 5: Filter near-constant indicators (< 1% minority prevalence) strictly on training split
    min_count_threshold = MIN_PREVALENCE * len(df_train_raw)
    retained_features = []
    dropped_features = []
    for col in all_feature_cols:
        vc = df_train_raw[col].value_counts()
        if len(vc) < 2 or vc.min() < min_count_threshold:
            dropped_features.append(col)
        else:
            retained_features.append(col)

    df_train = df_train_raw[retained_features + ["Narrative"]].copy()
    df_test = df_test_raw[retained_features + ["Narrative"]].copy()

    # Step 6: Handle "Result.General.None Reported / Taken" as operational non-occurrence examples.
    # Keep rows that had either >=1 retained operational Result.* OR "None Reported / Taken",
    # then remove the "None Reported / Taken" column so those rows act as all-zero-outcome examples
    # for the 26 operational Result.* targets.
    none_reported_col = "Result.General.None Reported / Taken"
    operational_result_cols = [
        c for c in retained_features if c.startswith("Result.") and c != none_reported_col
    ]

    train_is_none_rep = (
        df_train[none_reported_col] == 1 if none_reported_col in df_train.columns else pd.Series(False, index=df_train.index)
    )
    test_is_none_rep = (
        df_test[none_reported_col] == 1 if none_reported_col in df_test.columns else pd.Series(False, index=df_test.index)
    )

    train_keep = (df_train[operational_result_cols].sum(axis=1) > 0) | train_is_none_rep
    test_keep = (df_test[operational_result_cols].sum(axis=1) > 0) | test_is_none_rep
    n_dropped_zero_res_train = int((~train_keep).sum())
    n_dropped_zero_res_test = int((~test_keep).sum())
    n_none_reported_train = int((train_keep & train_is_none_rep).sum())
    n_none_reported_test = int((test_keep & test_is_none_rep).sum())

    if none_reported_col in retained_features:
        retained_features = [c for c in retained_features if c != none_reported_col]
        dropped_features.append(none_reported_col)

    df_train = df_train.loc[train_keep, retained_features + ["Narrative"]].reset_index(drop=True)
    df_test = df_test.loc[test_keep, retained_features + ["Narrative"]].reset_index(drop=True)
    result_cols = operational_result_cols

    # Sanity check: ensure ZERO exact duplicate binary columns in training set
    col_signatures = {}
    duplicate_pairs = []
    for col in retained_features:
        sig = df_train[col].to_numpy().tobytes()
        if sig in col_signatures:
            duplicate_pairs.append((col_signatures[sig], col))
        else:
            col_signatures[sig] = col
    assert len(duplicate_pairs) == 0, f"Found duplicate binary columns: {duplicate_pairs}"

    # Save processed splits, updated event_structure.json, and full traceability report
    df_train.to_csv(os.path.join(PATH_DF_OUT_DIR, "ASRS_train.csv"), index=False)
    df_test.to_csv(os.path.join(PATH_DF_OUT_DIR, "ASRS_test.csv"), index=False)

    event_structure = build_event_structure(retained_features)
    with open(PATH_EVENT_STRUCTURE, "w", encoding="utf-8") as f:
        json.dump(event_structure, f, indent=4)

    df_combined = pd.concat([df_train, df_test], ignore_index=True)

    # Keep top unmatched tokens (>= 20 occurrences) for transparency
    top_unmatched = {
        col: sorted(
            [(tok, cnt) for tok, cnt in toks.items() if cnt >= 20],
            key=lambda x: -x[1],
        )
        for col, toks in unmatched_tokens.items()
    }
    top_unmatched = {k: v for k, v in top_unmatched.items() if v}

    report = {
        "funnel": {
            "raw_reports": n_raw,
            "raw_columns": n_raw_cols,
            "multi_entity_columns_checked": len(multi_entity_cols),
            "dropped_multi_entity_reports": n_dropped_multi,
            "single_entity_reports": n_single,
            "missing_narrative_in_single": n_missing_narrative,
            "missing_result_in_single": n_missing_result,
            "valid_reports_before_split": n_valid,
            "train_before_post_filter_zero_result": len(df_train_raw),
            "test_before_post_filter_zero_result": len(df_test_raw),
            "dropped_zero_retained_result_train": n_dropped_zero_res_train,
            "dropped_zero_retained_result_test": n_dropped_zero_res_test,
            "none_reported_operational_negative_train": n_none_reported_train,
            "none_reported_operational_negative_test": n_none_reported_test,
            "final_train_events": len(df_train),
            "final_test_events": len(df_test),
            "final_total_events": len(df_combined),
        },
        "feature_selection": {
            "min_prevalence_train": MIN_PREVALENCE,
            "total_binarized_features": n_binarized_features,
            "dropped_rare_or_constant_features": len(dropped_features),
            "retained_features": len(retained_features),
            "duplicate_binary_column_pairs_in_train": len(duplicate_pairs),
            "retained_result_columns": result_cols,
        },
        "table_1_combined": compute_dataset_stats(df_combined),
        "table_1_train": compute_dataset_stats(df_train),
        "table_1_test": compute_dataset_stats(df_test),
        "top_unmatched_tokens_ge_20": top_unmatched,
    }

    with open(PATH_REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== PREPROCESSING SUMMARY ===")
    print(json.dumps(report["funnel"], indent=2))
    print("\n=== TABLE I (COMBINED) ===")
    print(json.dumps(report["table_1_combined"], indent=2))
    print("\n=== FEATURE SELECTION ===")
    print(
        f"Binarized: {n_binarized_features} -> Retained (train >=1%): {len(retained_features)} "
        f"(Dropped: {len(dropped_features)}), Duplicate pairs: {len(duplicate_pairs)}"
    )
    print(f"Retained Result columns ({len(result_cols)}): {result_cols}")
    print("\n=== TOP UNMATCHED TOKENS (>=20) ===")
    print(json.dumps(top_unmatched, indent=2))


if __name__ == "__main__":
    main()
