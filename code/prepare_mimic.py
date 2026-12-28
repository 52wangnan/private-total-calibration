"""Extracts the two cohorts of MIMIC-IV 3.1 and writes one table per cohort with the columns that studies.py
needs.

Requires a DuckDB database of MIMIC-IV 3.1 with the derived tables (schema mimiciv_derived), built with the
scripts of the MIMIC Code Repository (folders buildmimic/duckdb and concepts_duckdb).  The access to the data
requires a data use agreement with PhysioNet; the tables contain one row per patient and must stay on the
computer of the person who has signed it.  Only counts are printed.

usage: python prepare_mimic.py <database file> <output folder>       writes icu_drug (ppi_v5.parquet) and
icu_albumin (albumin_v5.parquet)

Both cohorts contain the first suitable stay of adults who were alive and in intensive care 24 hours after
admission to the unit. ppi: invasive ventilation within 24 hours, first order of an acid-suppressing drug
between 6 hours before and 24 hours after admission, no principal diagnosis of upper gastrointestinal
bleeding; treated = proton pump inhibitor, untreated = histamine-2 receptor antagonist. albumin: Sepsis-3
within 24 hours, crystalloid fluids within 24 hours, no cardiac surgery, cirrhosis, burns or nephrotic
syndrome; treated = albumin within 24 hours as well. Covariates are measured from 6 hours before to 6 hours
after admission (until the first albumin, if it comes earlier) or come from earlier admissions."""
import os, sys
import duckdb

PPI = "omeprazole|pantoprazole|esomeprazole|lansoprazole|rabeprazole"
H2RA = "famotidine|ranitidine|cimetidine|nizatidine"

PPI_SQL = f"""
CREATE OR REPLACE TEMP TABLE s0 AS
SELECT d.*, i.first_careunit, a.admission_type, a.insurance, a.marital_status, a.language, a.deathtime
FROM mimiciv_derived.icustay_detail d
JOIN mimiciv_icu.icustays i USING (stay_id)
JOIN mimiciv_hosp.admissions a ON a.hadm_id = d.hadm_id;

CREATE OR REPLACE TEMP TABLE s1 AS SELECT * FROM s0 WHERE admission_age >= 18;
CREATE OR REPLACE TEMP TABLE s2 AS SELECT * FROM s1 s
WHERE EXISTS (SELECT 1 FROM mimiciv_derived.ventilation v
              WHERE v.stay_id = s.stay_id AND v.ventilation_status IN ('InvasiveVent', 'Tracheostomy')
                AND v.starttime < s.icu_intime + INTERVAL 24 HOUR AND v.endtime > s.icu_intime);
CREATE OR REPLACE TEMP TABLE s3 AS SELECT * FROM s2
QUALIFY ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY icu_intime) = 1;
CREATE OR REPLACE TEMP TABLE s4 AS SELECT * FROM s3
WHERE icu_outtime >= icu_intime + INTERVAL 24 HOUR
  AND (deathtime IS NULL OR deathtime > icu_intime + INTERVAL 24 HOUR);

CREATE OR REPLACE TEMP TABLE gib AS
SELECT DISTINCT hadm_id FROM mimiciv_hosp.diagnoses_icd
WHERE seq_num = 1 AND (
  (icd_version = 9 AND (icd_code LIKE '578%' OR icd_code LIKE '5307%' OR icd_code IN ('53082', '4560', '45620')
                        OR regexp_matches(icd_code, '^53[1-4][0246]')))
  OR (icd_version = 10 AND (regexp_matches(icd_code, '^K92[0-2]') OR regexp_matches(icd_code, '^K2[5-8][0246]')
                            OR icd_code IN ('I8501', 'I8511') OR icd_code LIKE 'K226%')));
CREATE OR REPLACE TEMP TABLE s5 AS SELECT * FROM s4 WHERE hadm_id NOT IN (SELECT hadm_id FROM gib);

CREATE OR REPLACE TEMP TABLE asupp AS
SELECT s.stay_id, p.starttime,
       regexp_matches(lower(p.drug), '{PPI}') AS is_ppi,
       regexp_matches(lower(p.drug), '{H2RA}') AS is_h2ra
FROM s5 s JOIN mimiciv_hosp.prescriptions p ON p.hadm_id = s.hadm_id
WHERE p.starttime < s.icu_intime + INTERVAL 24 HOUR
  AND regexp_matches(lower(p.drug), '{PPI}|{H2RA}');

CREATE OR REPLACE TEMP TABLE prevalent AS
SELECT DISTINCT a.stay_id FROM asupp a JOIN s5 s USING (stay_id)
WHERE a.starttime < s.icu_intime - INTERVAL 6 HOUR;
CREATE OR REPLACE TEMP TABLE s6 AS SELECT * FROM s5 WHERE stay_id NOT IN (SELECT stay_id FROM prevalent);

CREATE OR REPLACE TEMP TABLE first_order AS
WITH w AS (
  SELECT a.* FROM asupp a JOIN s6 s USING (stay_id)
  WHERE a.starttime >= s.icu_intime - INTERVAL 6 HOUR),
f AS (SELECT stay_id, MIN(starttime) AS first_time FROM w GROUP BY stay_id)
SELECT f.stay_id, f.first_time, MAX(w.is_ppi::INT) AS ppi_first, MAX(w.is_h2ra::INT) AS h2ra_first
FROM f JOIN w ON w.stay_id = f.stay_id AND w.starttime = f.first_time
GROUP BY f.stay_id, f.first_time;

CREATE OR REPLACE TEMP TABLE s7 AS
SELECT s.*, fo.first_time, fo.ppi_first, fo.h2ra_first FROM s6 s JOIN first_order fo USING (stay_id);
CREATE OR REPLACE TEMP TABLE s8 AS SELECT * FROM s7 WHERE ppi_first + h2ra_first = 1;

CREATE OR REPLACE TEMP TABLE base AS
SELECT *, icu_intime - INTERVAL 6 HOUR AS base_start, icu_intime + INTERVAL 6 HOUR AS base_end FROM s8;
"""

ALBUMIN_SQL = """
CREATE OR REPLACE TEMP TABLE alb_items AS
SELECT itemid FROM mimiciv_icu.d_items WHERE linksto = 'inputevents' AND label ILIKE '%albumin%';
CREATE OR REPLACE TEMP TABLE cry_items AS
SELECT itemid FROM mimiciv_icu.d_items
WHERE linksto = 'inputevents'
  AND (label ILIKE 'NaCl 0.9%' OR label = 'LR' OR label ILIKE '%Ringer%' OR label ILIKE '%PlasmaLyte%'
       OR label ILIKE '%Plasma-Lyte%')
  AND label NOT ILIKE '%flush%';

CREATE OR REPLACE TEMP TABLE s0 AS
SELECT d.*, i.first_careunit, a.admission_type, a.insurance, a.marital_status, a.language, a.deathtime,
       s3.suspected_infection_time, s3.sofa_time, s3.sepsis3
FROM mimiciv_derived.icustay_detail d
JOIN mimiciv_icu.icustays i USING (stay_id)
JOIN mimiciv_hosp.admissions a ON a.hadm_id = d.hadm_id
LEFT JOIN mimiciv_derived.sepsis3 s3 ON s3.stay_id = d.stay_id;

CREATE OR REPLACE TEMP TABLE s1 AS SELECT * FROM s0 WHERE admission_age >= 18;
CREATE OR REPLACE TEMP TABLE s2 AS SELECT * FROM s1
WHERE sepsis3 AND suspected_infection_time <= icu_intime + INTERVAL 24 HOUR
  AND sofa_time <= icu_intime + INTERVAL 24 HOUR;
CREATE OR REPLACE TEMP TABLE s3 AS SELECT * FROM s2
QUALIFY ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY icu_intime) = 1;
CREATE OR REPLACE TEMP TABLE s4 AS SELECT * FROM s3
WHERE icu_outtime >= icu_intime + INTERVAL 24 HOUR
  AND (deathtime IS NULL OR deathtime > icu_intime + INTERVAL 24 HOUR);

CREATE OR REPLACE TEMP TABLE excl AS
SELECT DISTINCT hadm_id FROM mimiciv_hosp.diagnoses_icd
WHERE (icd_version = 9 AND (icd_code LIKE '5712%' OR icd_code LIKE '5715%' OR icd_code LIKE '5716%'
                             OR icd_code LIKE '94%' OR icd_code LIKE '581%'))
   OR (icd_version = 10 AND (icd_code LIKE 'K703%' OR icd_code LIKE 'K717%' OR icd_code LIKE 'K74%'
                              OR regexp_matches(icd_code, '^T(2[0-9]|3[0-2])') OR icd_code LIKE 'N04%'));
CREATE OR REPLACE TEMP TABLE s5 AS SELECT * FROM s4 WHERE hadm_id NOT IN (SELECT hadm_id FROM excl);

CREATE OR REPLACE TEMP TABLE csurg AS
SELECT DISTINCT s.stay_id FROM s5 s JOIN mimiciv_hosp.services sv
  ON sv.hadm_id = s.hadm_id AND sv.curr_service = 'CSURG' AND sv.transfertime <= s.icu_intime + INTERVAL 24 HOUR;
CREATE OR REPLACE TEMP TABLE s6 AS SELECT * FROM s5
WHERE first_careunit NOT ILIKE '%Cardiac Vascular%' AND stay_id NOT IN (SELECT stay_id FROM csurg);

CREATE OR REPLACE TEMP TABLE ie24 AS
SELECT ie.stay_id, ie.itemid, ie.starttime, ie.amount, lower(ie.amountuom) AS uom,
       ie.itemid IN (SELECT itemid FROM alb_items) AS is_alb
FROM s6 s JOIN mimiciv_icu.inputevents ie
  ON ie.stay_id = s.stay_id
 AND ie.starttime >= s.icu_intime AND ie.starttime < s.icu_intime + INTERVAL 24 HOUR
 AND ie.amount > 0 AND coalesce(ie.statusdescription, '') <> 'Rewritten'
 AND (ie.itemid IN (SELECT itemid FROM alb_items) OR ie.itemid IN (SELECT itemid FROM cry_items));

CREATE OR REPLACE TEMP TABLE fluids AS
SELECT stay_id,
  MIN(starttime) FILTER (WHERE is_alb) AS first_alb,
  MAX((itemid IN (220861, 220862))::INT) FILTER (WHERE is_alb) AS alb_hi,
  SUM(amount) FILTER (WHERE NOT is_alb AND uom = 'ml') AS cry_ml_24h
FROM ie24 GROUP BY stay_id;

CREATE OR REPLACE TEMP TABLE s7 AS
SELECT s.*, f.first_alb, coalesce(f.alb_hi, 0) AS alb_hi, f.cry_ml_24h
FROM s6 s JOIN fluids f USING (stay_id) WHERE f.cry_ml_24h > 0;

CREATE OR REPLACE TEMP TABLE base AS
SELECT *, icu_intime - INTERVAL 6 HOUR AS base_start,
       CASE WHEN first_alb IS NULL THEN icu_intime + INTERVAL 6 HOUR
            ELSE LEAST(icu_intime + INTERVAL 6 HOUR, first_alb) END AS base_end
FROM s7;

CREATE OR REPLACE TEMP TABLE cry_base AS
SELECT b.stay_id, coalesce(SUM(ie.amount) FILTER (WHERE NOT ie.is_alb AND ie.uom = 'ml'
                                                  AND ie.starttime < b.base_end), 0) AS crystalloid_ml_base
FROM base b LEFT JOIN ie24 ie USING (stay_id) GROUP BY b.stay_id;
"""

MEASUREMENTS_SQL = """
CREATE OR REPLACE TEMP TABLE hx AS
WITH
chem AS (
  SELECT b.stay_id, MIN(c.albumin) AS albumin_min, MAX(c.creatinine) AS creatinine_max,
         MAX(c.bun) AS bun_max, MIN(c.bicarbonate) AS bicarbonate_min
  FROM base b JOIN mimiciv_derived.chemistry c
    ON c.subject_id = b.subject_id AND c.charttime BETWEEN b.base_start AND b.base_end
  GROUP BY b.stay_id),
cbc AS (
  SELECT b.stay_id, MIN(c.platelet) AS platelets_min, MAX(c.wbc) AS wbc_max, MIN(c.hemoglobin) AS hemoglobin_min
  FROM base b JOIN mimiciv_derived.complete_blood_count c
    ON c.subject_id = b.subject_id AND c.charttime BETWEEN b.base_start AND b.base_end
  GROUP BY b.stay_id),
coag AS (
  SELECT b.stay_id, MAX(c.inr) AS inr_max
  FROM base b JOIN mimiciv_derived.coagulation c
    ON c.subject_id = b.subject_id AND c.charttime BETWEEN b.base_start AND b.base_end
  GROUP BY b.stay_id),
enz AS (
  SELECT b.stay_id, MAX(e.bilirubin_total) AS bilirubin_max
  FROM base b JOIN mimiciv_derived.enzyme e
    ON e.subject_id = b.subject_id AND e.charttime BETWEEN b.base_start AND b.base_end
  GROUP BY b.stay_id),
bgas AS (
  SELECT b.stay_id, MAX(g.lactate) AS lactate_max, MIN(g.ph) AS ph_min
  FROM base b JOIN mimiciv_derived.bg g
    ON g.subject_id = b.subject_id AND g.charttime BETWEEN b.base_start AND b.base_end
  GROUP BY b.stay_id),
vit AS (
  SELECT b.stay_id, AVG(v.mbp) AS mbp_mean, MIN(v.mbp) AS mbp_min, AVG(v.heart_rate) AS heart_rate_mean,
         AVG(v.resp_rate) AS resp_rate_mean, AVG(v.temperature) AS temperature_mean, AVG(v.spo2) AS spo2_mean
  FROM base b JOIN mimiciv_derived.vitalsign v
    ON v.stay_id = b.stay_id AND v.charttime BETWEEN b.icu_intime AND b.base_end
  GROUP BY b.stay_id),
sofa_b AS (
  SELECT b.stay_id,
         arg_max(s.sofa_24hours, s.hr) FILTER (WHERE s.endtime <= b.base_end) AS sofa_pre,
         max(s.sofa_24hours) FILTER (WHERE s.hr = 0) AS sofa_h0
  FROM base b JOIN mimiciv_derived.sofa s ON s.stay_id = b.stay_id AND s.hr >= 0
  GROUP BY b.stay_id),
wt AS (
  SELECT b.stay_id, arg_min(w.weight, w.starttime) AS weight
  FROM base b JOIN mimiciv_derived.weight_durations w ON w.stay_id = b.stay_id
  GROUP BY b.stay_id),
alb_recent AS (
  SELECT b.stay_id, arg_max(c.albumin, (c.charttime, c.specimen_id)) AS albumin_recent
  FROM base b JOIN mimiciv_derived.chemistry c
    ON c.subject_id = b.subject_id AND c.albumin IS NOT NULL
   AND c.charttime BETWEEN b.base_end - INTERVAL 7 DAY AND b.base_end
  GROUP BY b.stay_id),
vaso AS (
  SELECT DISTINCT b.stay_id FROM base b JOIN mimiciv_derived.norepinephrine_equivalent_dose n
    ON n.stay_id = b.stay_id AND n.starttime < b.base_end AND n.endtime > b.base_start),
vent AS (
  SELECT DISTINCT b.stay_id FROM base b JOIN mimiciv_derived.ventilation v
    ON v.stay_id = b.stay_id AND v.ventilation_status IN ('InvasiveVent', 'Tracheostomy')
   AND v.starttime < b.base_end AND v.endtime > b.base_start)
SELECT
  b.stay_id,
  b.admission_age AS age, (b.gender = 'M')::INT AS male, wt.weight,
  coalesce(sofa_b.sofa_pre, sofa_b.sofa_h0) AS sofa,
  bgas.lactate_max, bgas.ph_min, chem.albumin_min, alb_recent.albumin_recent,
  chem.creatinine_max, chem.bun_max, chem.bicarbonate_min,
  cbc.platelets_min, cbc.wbc_max, cbc.hemoglobin_min, enz.bilirubin_max, coag.inr_max,
  vit.mbp_mean, vit.mbp_min, vit.heart_rate_mean, vit.resp_rate_mean, vit.temperature_mean, vit.spo2_mean,
  (vaso.stay_id IS NOT NULL)::INT AS vasopressor_base,
  (vent.stay_id IS NOT NULL)::INT AS invasive_vent_base,
  date_diff('hour', b.admittime, b.icu_intime) / 24.0 AS pre_icu_days,
  (b.admission_type ILIKE '%EMER%' OR b.admission_type ILIKE '%URGENT%')::INT AS emergency_admission,
  (b.first_careunit = 'Medical Intensive Care Unit (MICU)')::INT AS unit_micu,
  (b.first_careunit = 'Surgical Intensive Care Unit (SICU)')::INT AS unit_sicu,
  (b.first_careunit ILIKE '%Cardiac Vascular%')::INT AS unit_cvicu,
  (b.first_careunit ILIKE '%Coronary Care%')::INT AS unit_ccu,
  (b.first_careunit ILIKE '%Trauma SICU%')::INT AS unit_tsicu,
  (b.first_careunit ILIKE '%Neuro%')::INT AS unit_neuro
FROM base b
LEFT JOIN chem USING (stay_id) LEFT JOIN cbc USING (stay_id) LEFT JOIN coag USING (stay_id)
LEFT JOIN enz USING (stay_id) LEFT JOIN bgas USING (stay_id) LEFT JOIN vit USING (stay_id)
LEFT JOIN sofa_b USING (stay_id) LEFT JOIN wt USING (stay_id) LEFT JOIN alb_recent USING (stay_id)
LEFT JOIN vaso USING (stay_id) LEFT JOIN vent USING (stay_id);
"""

PRIOR_MEDS = {"prior_ppi": "omeprazole|pantoprazole|esomeprazole|lansoprazole|rabeprazole",
    "prior_h2ra": "famotidine|ranitidine|cimetidine|nizatidine",
    "prior_statin": "atorvastatin|simvastatin|rosuvastatin|pravastatin|lovastatin|pitavastatin|fluvastatin",
    "prior_anticoag": "warfarin|apixaban|rivaroxaban|dabigatran|edoxaban",
    "prior_betablocker": "metoprolol|atenolol|carvedilol|propranolol|bisoprolol|labetalol|nadolol",
    "prior_loop_diuretic": "furosemide|bumetanide|torsemide", "prior_insulin": "insulin",
    "prior_steroid": "prednisone|prednisolone|methylprednisolone|hydrocortisone|dexamethasone",}
PRIOR_DX = {"prior_chf": "congestive_heart_failure", "prior_copd": "chronic_pulmonary_disease",
    "prior_diabetes": "GREATEST(diabetes_without_cc, diabetes_with_cc)", "prior_renal": "renal_disease",
    "prior_cancer": "GREATEST(malignant_cancer, metastatic_solid_tumor)",
    "prior_liver": "GREATEST(mild_liver_disease, severe_liver_disease)",
    "prior_cerebrovascular": "cerebrovascular_disease", "prior_mi": "myocardial_infarct",
    "prior_peptic_ulcer": "peptic_ulcer_disease",}


def history_sql():
    med_cols = ",\n  ".join(f"MAX(regexp_matches(lower(p.drug), '{pat}')::INT) AS {name}" for name,
        pat in PRIOR_MEDS.items())
    dx_cols = ",\n  ".join(f"MAX({expr}) AS {name}" for name, expr in PRIOR_DX.items())
    med_sel = ", ".join(f"coalesce(med.{n}, 0) AS {n}" for n in PRIOR_MEDS)
    dx_sel = ", ".join(f"coalesce(dx.{n}, 0) AS {n}" for n in PRIOR_DX)
    return f"""
CREATE OR REPLACE TEMP TABLE prior_adm AS
SELECT b.stay_id, b.admittime AS index_admittime, a.hadm_id AS prior_hadm, a.admittime, a.dischtime
FROM base b JOIN mimiciv_hosp.admissions a
  ON a.subject_id = b.subject_id AND a.hadm_id <> b.hadm_id AND a.dischtime <= b.admittime;

CREATE OR REPLACE TEMP TABLE ix AS
WITH
cnt AS (
  SELECT stay_id, COUNT(*) AS prior_adm_any,
         COUNT(*) FILTER (WHERE admittime >= index_admittime - INTERVAL 365 DAY) AS prior_adm_1y,
         SUM(date_diff('hour', admittime, dischtime)) FILTER (WHERE admittime >= index_admittime - INTERVAL 365 DAY) / 24.0
           AS prior_hosp_days_1y
  FROM prior_adm GROUP BY stay_id),
icu AS (
  SELECT pa.stay_id, COUNT(DISTINCT i.stay_id) AS prior_icu_any
  FROM prior_adm pa JOIN mimiciv_icu.icustays i ON i.hadm_id = pa.prior_hadm GROUP BY pa.stay_id),
dx AS (
  SELECT pa.stay_id, MAX(c.charlson_comorbidity_index - c.age_score) AS prior_cci,
  {dx_cols}
  FROM prior_adm pa JOIN mimiciv_derived.charlson c ON c.hadm_id = pa.prior_hadm GROUP BY pa.stay_id),
med AS (
  SELECT pa.stay_id,
  {med_cols}
  FROM prior_adm pa JOIN mimiciv_hosp.prescriptions p ON p.hadm_id = pa.prior_hadm GROUP BY pa.stay_id)
SELECT
  b.stay_id,
  (b.insurance = 'Medicare')::INT AS ins_medicare,
  (b.insurance = 'Medicaid')::INT AS ins_medicaid,
  (b.insurance = 'Private')::INT AS ins_private,
  (b.marital_status = 'MARRIED')::INT AS married,
  (b.language = 'English')::INT AS english,
  (b.race ILIKE 'WHITE%')::INT AS race_white,
  (b.race ILIKE 'BLACK%')::INT AS race_black,
  (cnt.stay_id IS NULL)::INT AS no_prior_adm,
  coalesce(cnt.prior_adm_1y, 0) AS prior_adm_1y,
  coalesce(cnt.prior_hosp_days_1y, 0) AS prior_hosp_days_1y,
  coalesce(icu.prior_icu_any, 0) AS prior_icu_any,
  coalesce(dx.prior_cci, 0) AS prior_cci,
  {dx_sel},
  {med_sel},
  b.insurance AS insurance_raw
FROM base b
LEFT JOIN cnt USING (stay_id) LEFT JOIN icu USING (stay_id)
LEFT JOIN dx USING (stay_id) LEFT JOIN med USING (stay_id);
"""


OUTCOMES = """
  b.hospital_expire_flag AS death_hosp,
  (b.dod IS NOT NULL AND b.dod <= CAST(b.icu_intime AS DATE) + INTERVAL 28 DAY)::INT AS death_28d,
  (b.dod IS NOT NULL AND b.dod <= CAST(b.icu_intime AS DATE) + INTERVAL 90 DAY)::INT AS death_90d,
  (b.dod IS NOT NULL AND b.dod <= CAST(b.icu_intime AS DATE) + INTERVAL 365 DAY)::INT AS death_1y"""
FINAL = {"ppi": f"""SELECT b.stay_id, b.hadm_id, b.ppi_first AS t, {OUTCOMES}, hx.* EXCLUDE (stay_id), ix.* EXCLUDE (stay_id)
FROM base b JOIN hx USING (stay_id) JOIN ix USING (stay_id) ORDER BY b.stay_id""", "albumin": f"""SELECT b.stay_id, b.hadm_id, (b.first_alb IS NOT NULL)::INT AS t, {OUTCOMES}, hx.* EXCLUDE (stay_id),
cb.crystalloid_ml_base, ix.* EXCLUDE (stay_id) FROM base b JOIN hx USING (stay_id) JOIN ix USING (stay_id) JOIN cry_base cb USING (stay_id) ORDER BY b.stay_id"""}
AFTER_SQL = """SELECT d.stay_id, a.discharge_location AS place, (SELECT count(*) FROM mimiciv_hosp.admissions n WHERE n.subject_id = a.subject_id
AND n.admittime > a.dischtime AND n.admittime <= i.intime + INTERVAL 90 DAY) AS later
FROM d JOIN mimiciv_hosp.admissions a USING (hadm_id) JOIN mimiciv_icu.icustays i ON i.stay_id = d.stay_id"""
HOME = ("HOME", "HOME HEALTH CARE", "AGAINST ADVICE")
DROP = ["stay_id", "hadm_id", "place", "later", "insurance_raw", "death_28d", "death_90d", "death_1y"]


def main(database, folder):
    c = duckdb.connect(database, read_only=True)
    c.execute(f"SET memory_limit='{os.environ.get('MEMORY', '4GB')}'")
    c.execute(f"SET threads={os.environ.get('THREADS', '4')}")
    c.execute("SET preserve_insertion_order=false")
    for name, sql in (("ppi", PPI_SQL), ("albumin", ALBUMIN_SQL)):
        for part in (sql, MEASUREMENTS_SQL, history_sql()):
            c.execute(part)
        d = c.execute(FINAL[name]).df()
        c.register("d", d[["stay_id", "hadm_id"]])
        a = c.execute(AFTER_SQL).df()
        assert len(a) == len(d)
        d = d.merge(a, on="stay_id", how="left")
        d["dead"] = ((d.death_90d == 1) | (d.death_hosp == 1)).astype(int)
        d["facility"] = ((d.dead == 0) & ~d.place.isin(HOME) & d.place.notna()).astype(int)
        d["readmission"] = (d.later > 0).astype(int)
        print(name, "patients", len(d), "treated", int(d.t.sum()), "dead", int(d.dead.sum()), "care facility",
            int(d.facility.sum()), "readmitted", int(d.readmission.sum()))
        d.drop(columns=DROP).to_parquet(os.path.join(folder, name+"_v5.parquet"))
        c.unregister("d")


if __name__ == "__main__":
    main(*sys.argv[1:3])
