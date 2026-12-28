"""Extracts the cohort of the benchmark study from the eICU Collaborative Research Database 2.0 and writes the
table that studies.py needs.

The access to the data requires a data use agreement with PhysioNet; the table contains one row per patient
and must stay on the computer of the person who has signed it.  Only counts are printed.

usage: python prepare_eicu.py <folder with the csv.gz files> <output folder>       writes eicu_v4.parquet

The cohort contains the first stay in intensive care of every patient with a prediction of the risk of death
in hospital by APACHE IVa."""
import os, sys, pandas as pd


def main(raw, folder):
    read = lambda f, c=None: pd.read_csv(os.path.join(raw, f+".csv.gz"), usecols=c)
    p = read("patient", ["patientunitstayid", "uniquepid", "hospitaldischargeyear",
        "patienthealthsystemstayid", "unitvisitnumber", "gender", "age", "ethnicity", "unittype",
        "unitadmitsource", "hospitalid", "hospitaldischargelocation"])
    r = read("apachePatientResult", ["patientunitstayid", "apacheversion", "predictedhospitalmortality",
        "actualhospitalmortality", "actualicumortality", "actualiculos"])
    r = r[r.apacheversion == "IVa"]
    d = p.merge(r, on="patientunitstayid").merge(read("apachePredVar",
        ["patientunitstayid", "ventday1", "metastaticcancer", "diabetes"]), on="patientunitstayid",
        how="left").merge(read("hospital"), on="hospitalid", how="left")
    d["pred"] = pd.to_numeric(d.predictedhospitalmortality, errors="coerce")
    d = d[d.pred > 0]
    d = d.sort_values(["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid",
        "unitvisitnumber"]).drop_duplicates("uniquepid").reset_index(drop=True)
    teach = d.teachingstatus.astype(str).str.lower().isin(["t", "true", "1"])
    y = (d.actualhospitalmortality == "EXPIRED")*1
    place = d.hospitaldischargelocation
    out = pd.DataFrame(dict(gender=d.gender, age=d.age.astype(str), ethnicity=d.ethnicity,
        unittype=d.unittype, src=d.unitadmitsource, teach=teach, region=d.region, pred=d.pred, y=y,
        icu=(d.actualicumortality == "EXPIRED")*1, los=pd.to_numeric(d.actualiculos, errors="coerce"),
        vent=d.ventday1, met=d.metastaticcancer, dm=d.diabetes,
        hospital=d.hospitalid.astype("category").cat.codes, home=place.eq("Home"),
        facility=((y == 0) & (place != "Home") & place.notna())*1))
    print("patients", len(out), "hospitals", out.hospital.nunique(), "teaching", int(teach.sum()), "dead",
        int(y.sum()), "care facility", int(out.facility.sum()))
    out.to_parquet(os.path.join(folder, "eicu_v4.parquet"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
