import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

os.chdir(os.path.dirname(os.path.abspath(__file__)))

path_df_in = "./../data/datasets/ASRS_DBOnline.csv"
path_df_out_dir = "./../data/datasets/"

df = pd.read_csv(path_df_in, low_memory=False)

desired_columns = [
    "Flight Conditions",
    "Weather Elements / Visibility",
    "Work Environment Factor",
    "Light",
    "Aircraft Operator",
    "Flight Plan",
    "Mission",
    "Flight Phase",
    "Route In Use",
    "Airspace",
    "Maintenance Status.Maintenance Deferred",
    "Maintenance Status.Records Complete",
    "Maintenance Status.Released For Service",
    "Maintenance Status.Required / Correct Doc On Board",
    "Maintenance Status.Maintenance Type",
    "Maintenance Status.Maintenance Items Involved",
    "Cabin Lighting",
    "Problem",
    "Function",
    "Qualification",
    "Cabin Activity",
    "Human Factors",
    "Anomaly",
    "Result",
    "Contributing Factors / Situations",
    "Primary Problem",
    "Narrative",
]

"""
# Dizionario delle categorie con le relative voci
categories = {
    "Flight Conditions": ["VMC", "IMC", "Mixed", "Marginal"],
    "Weather Elements / Visibility": ["Cloudy", "Fog", "Hail", "Haze / Smoke", "Icing", "Rain", "Snow", "Thunderstorm", "Turbulence", "Windshear", "Visibility (SM)"],
    "Work Environment Factors": ["Poor Lighting", "Glare", "Temperature - Extreme", "Excessive Humidity", "Excessive Wind (UAS)"],
    "Light": ["Dawn", "Daylight", "Dusk", "Night"],
    "Aircraft Operator": ["Air Carrier", "Air Taxi", "Commercial Operator (UAS)", "Corporate", "Fractional", "FBO", "Government", "Military", "Personal", "Recreational / Hobbyist (UAS)"],
    "Flight Plan": ["VFR", "IFR", "SVFR", "DVFR"],
    "Mission": ["Aerobatics", "Agriculture", "Ambulance", "Banner Tow", "Cargo / Freight / Delivery", "Communications (UAS)", "Passenger", "Photo Shoot / Video", "Surveying / Mapping (UAS)", "Ferry / Re-Positioning", "Personal", "Public Safety / Pursuit (UAS)", "Recreational / Hobbyist (UAS)", "Refueling", "Skydiving", "Tactical", "Search & Rescue", "Test Flight / Demonstration", "Traffic Watch", "Training", "Utility / Infrastructure"],
    "Flight Phase": ["Taxi", "Parked", "Ground / Preflight (UAS)", "Takeoff / Launch", "Initial Climb", "Climb", "Cruise", "Hovering (UAS)", "Return to Home (UAS)", "Descent", "Initial Approach", "Final Approach", "Landing"],
    "Route in Use": ["Direct", "Oceanic", "VFR Route", "Vectors", "Visual Approach", "None"],
    "Airspace": ["Class A", "Class B", "Class C", "Class D", "Class E", "Class G", "Special Use", "TFR"],
    "Maintenance Status": ["Maintenance Deferred? Y or N", "Records Complete? Y or N", "Released for Service? Y or N", "Requred / Correct Doc on Board Y or N", "Scheduled Maintenance", "Unscheduled Maintenance"],
    "Maintenance Items Involved": ["Inspection", "Installation", "Repair", "Testing", "Work Cards"],
    "Cabin Lighting": ["High", "Medium", "Low", "Off"],
    "Problem": ["Design", "Failed", "Improperly Operated", "Malfunctioning"],
    "Function.Flight Crew": ["Captain", "Check Pilot", "First Officer", "Flight Engineer/Second Officer", "Instructor", "Pilot Flying", "Pilot Not Flying", "Remote PIC (UAS)", "Person Manipulating Controls (UAS)", "Relief Pilot", "Single Pilot", "Trainee", "Visual Observer (UAS)"],
    "Qualification.Flight Crew": ["Student", "Sport/Recreational", "Private", "Commercial", "Air Transport Pilot (ATP)", "Remote Pilot (UAS)", "Public Aircraft Operations (UAS)", "Flight Instructor", "Multiengine", "Instrument", "Flight Engineer", "Rotorcraft", "Lighter-Than-Air", "Sea", "Glider"],
    "Function.Air Traffic Control": ["Approach", "Coordinator", "Departure", "Enroute", "Flight Data /Clearance Delivery", "Flight Service", "Ground", "Handoff/Assist", "Instructor", "Trainee", "Local", "Oceanic", "Supervisor/CIC", "Traffic Management"],
    "Qualification.Air Traffic Control": ["Fully Certified", "Developmental"],
    "Function.Maintenance": ["Inspector", "Instructor", "Lead Technician", "Parts/Stores Personnel", "Quality Assurance /Audit", "Technician", "Trainee"],
    "Qualification.Maintenance": ["Airframe", "Powerplant", "Apprentice", "Avionics", "Inspection Authority", "Nondestructive Testing", "Repairman"],
    "Function.Flight Attendant": ["Flight Attendant In Charge", "Flight Attendant (On Duty)", "Off Duty"],
    "Qualification.Flight Attendant": ["Current"],
    "FA - Cabin Activity": ["Boarding", "Deplaning", "Safety Related Duties", "Service"],
    "Function.Dispatch": ["Dispatcher"],
    "Qualification.Dispatch": ["Dispatcher"],
    "Function.Ground Personnel": ["Airport Personnel", "FBO Personnel", "Gate Agent/CSR", "Ramp", "Vehicle Driver"],
    "Human Factors": ["Communication Breakdown", "Confusion", "Distraction", "Fatigue", "Human-Machine Interface", "Physiological - Other", "Situational Awareness", "Time Pressure", "Training/Qualification", "Troubleshooting", "Workload"],
    "Anomaly.Aircraft Equipment": ["Critical", "Less Severe"],
    "Anomaly.Airspace Violation": ["All Types"],
    "Anomaly.ATC Issues": ["All Types"],
    "Anomaly.Flight Deck/Cabin/Aircraft Event": ["Illness / Injury", "Passenger Electronic Device", "Passenger Misconduct", "Smoke / Fire / Fumes / Odor"],
    "Anomaly.Conflict": ["NMAC", "Airborne Conflict", "Ground Conflict, Critical", "Ground Conflict, Less Severe"],
    "Anomaly.Deviation - Altitude": ["Crossing Restriction Not Met", "Excursion from Assigned Altitude", "Overshoot"],
    "Anomaly.Deviation - Speed": ["All Types"],
    "Anomaly.Deviation - Track/Heading": ["All Types"],
    "Anomaly.Deviation / Discrepancy - Procedural": ["Clearance", "FAR", "Hazardous Material Violation", "Landing without Clearance", "Maintenance", "MEL / CDL", "Published Material/Policy", "Security", "Unauthorized Flight Operations (UAS)", "Weight and Balance"],
    "Anomaly.Ground Excursion": ["Ramp", "Runway", "Taxiway"],
    "Anomaly.Ground Incursion": ["Ramp", "Runway", "Taxiway"],
    "Anomaly.Ground Event/Encounter": ["Aircraft", "FOD", "Fuel Issue", "Gear Up Landing", "Ground Equipment Issue", "Ground Strike - Aircraft", "Jet Blast", "Loss of Aircraft Control", "Loss of VLOS (UAS)", "Object", "Person / Animal / Bird", "Vehicle", "Weather / Turbulence"],
    "Anomaly.Inflight Event/Encounter": ["Aircraft", "CFTT/CFIT", "Fly Away (UAS)", "Fuel Issue", "Laser", "Loss of Aircraft Control", "Object", "Bird / Animal", "Unstabilized Approach", "VFR in IMC", "Wake Vortex Encounter", "Weather / Turbulence"],
    "Result.General": ["Evacuated", "Flight Cancelled / Delayed", "Maintenance Action", "Physical Injury / Incapacitation", "Police / Security Involved", "Release Refused / Aircraft not Accepted", "Work Refused", "None Reported / Taken"],
    "Result.Flight Crew": ["Became Reoriented", "Diverted", "Executed Go Around / Missed Approach", "Exited Penetrated Airspace", "FLC Overrode Automation", "FLC Complied with Automation / Advisory", "Inflight Shutdown", "Landed as Precaution", "Landed in Emergency Condition", "Overcame Equipment Problem", "Regained Aircraft Control", "Rejected Takeoff", "Requested ATC Assistance/Clarification", "Returned to Clearance", "Returned to Departure Airport", "Returned to Gate", "Returned to Home (UAS)", "Took Evasive Action"],
    "Result.Air Traffic Control": ["Issued Advisory/Alert", "Issued New Clearance", "Provided Assistance", "Separated Traffic"],
    "Result.Aircraft": ["Aircraft Damaged", "Automated Return to Home (UAS)", "Automation Overrode Flight Crew", "Equipment Problem Dissipated", "Lost Link (UAS)", "Lost / Unrecoverable (UAS)"],
    "Contributing Factors / Situations": ["Aircraft", "Airport", "Airspace Structure", "ATC Equip / Nav Facility / Buildings", "Chart or Publication", "Company Policy", "Equipment / Tooling", "Environment - Non Weather Related", "Human Factors", "Incorrect / Not Installed / Unavailable Part", "Logbook Entry", "Manuals", "MEL", "Procedure (inc. Airspace Authorization)", "Software and Automation", "Staffing", "Weather"],
    "Primary Problem": ["Aircraft", "Airport", "Airspace Structure", "ATC Equipment / Nav Facility / Buildings", "Chart or Publication", "Company Policy", "Equipment / Tooling", "Environment - Non-Weather Related", "Human Factors", "Incorrect / Not Installed / Unavailable Part", "Logbook Entry", "Manuals", "MEL", "Procedure", "Software and Automation", "Staffing", "Weather", "Ambiguous"]
}
"""

categories = {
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
        "Visibility (SM)",
    ],
    "Work Environment Factor": [
        "Poor Lighting",
        "Glare",
        "Temperature  Extreme",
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
    "Airspace": [
        "Class A",
        "Class B",
        "Class C",
        "Class D",
        "Class E",
        "Class G",
        "Special Use",
        "TFR",
    ],
    "Cabin Lighting": ["High", "Medium", "Low", "Off"],
    "Problem": ["Design", "Failed", "Improperly Operated", "Malfunctioning"],
    "Cabin Activity": ["Boarding", "Deplaning", "Safety Related Duties", "Service"],
    "Contributing Factors / Situations": [
        "Aircraft",
        "Airport",
        "Airspace Structure",
        "ATC Equip / Nav Facility / Buildings",
        "Chart or Publication",
        "Company Policy",
        "Equipment / Tooling",
        "Environment - Non Weather Related",
        "Human Factors",
        "Incorrect / Not Installed / Unavailable Part",
        "Logbook Entry",
        "Manuals",
        "MEL",
        "Procedure (inc. Airspace Authorization)",
        "Software and Automation",
        "Staffing",
        "Weather",
    ],
    "Primary Problem": [
        "Aircraft",
        "Airport",
        "Airspace Structure",
        "ATC Equipment / Nav Facility / Buildings",
        "Chart or Publication",
        "Company Policy",
        "Equipment / Tooling",
        "Environment - Non-Weather Related",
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
    "Human Factors": [
        "Communication Breakdown",
        "Confusion",
        "Distraction",
        "Fatigue",
        "Human-Machine Interface",
        "Physiological - Other",
        "Situational Awareness",
        "Time Pressure",
        "Training/Qualification",
        "Troubleshooting",
        "Workload",
    ],
    "Anomaly": {
        "Aircraft Equipment": ["Critical", "Less Severe"],
        "Airspace Violation": ["All Types"],
        "ATC Issue": ["All Types"],
        "Flight Deck/Cabin/Aircraft Event": [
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
            "Excursion from Assigned Altitude",
            "Overshoot",
        ],
        "Deviation - Speed": ["All Types"],
        "Deviation - Track/Heading": ["All Types"],
        "Deviation / Discrepancy - Procedural": [
            "Clearance",
            "FAR",
            "Hazardous Material Violation",
            "Landing without Clearance",
            "Maintenance",
            "MEL / CDL",
            "Published Material/Policy",
            "Security",
            "Unauthorized Flight Operations (UAS)",
            "Weight and Balance",
        ],
        "Ground Excursion": ["Ramp", "Runway", "Taxiway"],
        "Ground Incursion": ["Ramp", "Runway", "Taxiway"],
        "Ground Event/Encounter": [
            "Aircraft",
            "FOD",
            "Fuel Issue",
            "Gear Up Landing",
            "Ground Equipment Issue",
            "Ground Strike - Aircraft",
            "Jet Blast",
            "Loss of Aircraft Control",
            "Loss of VLOS (UAS)",
            "Object",
            "Person / Animal / Bird",
            "Vehicle",
            "Weather / Turbulence",
        ],
        "Inflight Event/Encounter": [
            "Aircraft",
            "CFTT/CFIT",
            "Fly Away (UAS)",
            "Fuel Issue",
            "Laser",
            "Loss of Aircraft Control",
            "Object",
            "Bird / Animal",
            "Unstabilized Approach",
            "VFR in IMC",
            "Wake Vortex Encounter",
            "Weather / Turbulence",
        ],
    },
    "Result": {
        "General": [
            "Evacuated",
            "Flight Cancelled / Delayed",
            "Maintenance Action",
            "Physical Injury / Incapacitation",
            "Police / Security Involved",
            "Release Refused / Aircraft not Accepted",
            "Work Refused",
            "None Reported / Taken",
        ],
        "Flight Crew": [
            "Became Reoriented",
            "Diverted",
            "Executed Go Around / Missed Approach",
            "Exited Penetrated Airspace",
            "FLC Overrode Automation",
            "FLC Complied with Automation / Advisory",
            "Inflight Shutdown",
            "Landed as Precaution",
            "Landed in Emergency Condition",
            "Overcame Equipment Problem",
            "Regained Aircraft Control",
            "Rejected Takeoff",
            "Requested ATC Assistance/Clarification",
            "Returned to Clearance",
            "Returned to Departure Airport",
            "Returned to Gate",
            "Returned to Home (UAS)",
            "Took Evasive Action",
        ],
        "Air Traffic Control": [
            "Issued Advisory/Alert",
            "Issued New Clearance",
            "Provided Assistance",
            "Separated Traffic",
        ],
        "Aircraft": [
            "Aircraft Damaged",
            "Automated Return to Home (UAS)",
            "Automation Overrode Flight Crew",
            "Equipment Problem Dissipated",
            "Lost Link (UAS)",
            "Lost / Unrecoverable (UAS)",
        ],
    },
    "Function": {
        "Flight Crew": [
            "Captain",
            "Check Pilot",
            "First Officer",
            "Flight Engineer/Second Officer",
            "Instructor",
            "Pilot Flying",
            "Pilot Not Flying",
            "Remote PIC (UAS)",
            "Person Manipulating Controls (UAS)",
            "Relief Pilot",
            "Single Pilot",
            "Trainee",
            "Visual Observer (UAS)",
        ],
        "Air Traffic Control": [
            "Approach",
            "Coordinator",
            "Departure",
            "Enroute",
            "Flight Data /Clearance Delivery",
            "Flight Service",
            "Ground",
            "Handoff/Assist",
            "Instructor",
            "Trainee",
            "Local",
            "Oceanic",
            "Supervisor/CIC",
            "Traffic Management",
        ],
        "Maintenance": [
            "Inspector",
            "Instructor",
            "Lead Technician",
            "Parts/Stores Personnel",
            "Quality Assurance /Audit",
            "Technician",
            "Trainee",
        ],
        "Flight Attendant": [
            "Flight Attendant In Charge",
            "Flight Attendant (On Duty)",
            "Off Duty",
        ],
        "Dispatch": ["Dispatcher"],
        "Ground Personnel": [
            "Airport Personnel",
            "FBO Personnel",
            "Gate Agent/CSR",
            "Ramp",
            "Vehicle Driver",
        ],
    },
    "Qualification": {
        "Flight Crew": [
            "Student",
            "Sport/Recreational",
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
    },
}

drop_index = []
for index in df.index:
    f = True
    for col in df.columns:
        if "1" in col:
            a = df.loc[index, col]
            if not pd.isna(df.loc[index, col]) or not df.loc[index, col] != "":
                f = False
                break
    if not f:
        drop_index.append(index)

df.drop(index=drop_index, inplace=True)

filtered_df = df[desired_columns]
filtered_df.reset_index(drop=True, inplace=True)

output = [{} for _ in range(len(filtered_df.index))]


for index in filtered_df.index:
    for col, vals in categories.items():

        if col in ["Function", "Qualification"]:
            for sub_cat, sub_vals in categories[col].items():
                for sub_val in sub_vals:
                    output[index][f"{col}.{sub_cat}.{sub_val}"] = 0

            if pd.isna(filtered_df.loc[index, col]) or filtered_df.loc[index, col] == "":
                continue

            items = [x.strip() for x in filtered_df.loc[index, col].split(";")]
            for item in items:
                for sub_cat, sub_vals in categories[col].items():
                    for sub_val in sub_vals:
                        if sub_val in item:
                            output[index][f"{col}.{sub_cat}.{sub_val}"] = 1

        elif col in ["Anomaly", "Result"]:
            for sub_cat, sub_vals in categories[col].items():
                for sub_val in sub_vals:
                    output[index][f"{col}.{sub_cat}.{sub_val}"] = 0

            if pd.isna(filtered_df.loc[index, col]) or filtered_df.loc[index, col] == "":
                continue

            items = [x.strip() for x in filtered_df.loc[index, col].split(";")]
            for item in items:
                for sub_cat, sub_vals in categories[col].items():
                    for sub_val in sub_vals:
                        if sub_val in item:
                            output[index][f"{col}.{sub_cat}.{sub_val}"] = 1

        else:
            if pd.isna(filtered_df.loc[index, col]) or filtered_df.loc[index, col] == "":
                for val in vals:
                    output[index][f"{col}.{val}"] = 0
                continue

            for val in vals:
                if val in filtered_df.loc[index, col]:
                    output[index][f"{col}.{val}"] = 1
                else:
                    output[index][f"{col}.{val}"] = 0
    output[index]["Narrative"] = filtered_df.loc[index, "Narrative"]

df = pd.DataFrame.from_dict(output)
print(len(df.index))
min = 100000
print(len(df.columns))
columns_to_drop = []
for c in df.columns:
    if c == "Narrative":
        continue
    vc = df[c].value_counts()

    if len(vc) == 1:
        columns_to_drop.append(c)
    else:

        if vc.min() < 0.01 * len(df):
            columns_to_drop.append(c)
        else:
            if vc.min() < min:
                min = vc.min()


df.drop(columns=columns_to_drop, inplace=True)

print(len(df.columns))
print(min)
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)

df_train.to_csv(os.path.join(path_df_out_dir, "ASRS_train.csv"), index=False)
df_test.to_csv(os.path.join(path_df_out_dir, "ASRS_test.csv"), index=False)
