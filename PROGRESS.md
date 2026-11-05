# XGBoost unseen-generalization study: progress

Status: **user ke kehne par roka gaya, 2026-11-05.** Branch `feature/base-model`, base commit `ef52cb1`.

## Khulasa

Koi training, scoring ya evaluation nahi chali. Is kaam se **koi naya model ya metric save nahi hua**.

| Step | Status | Note |
| --- | --- | --- |
| Setup: fetch, switch, pull | Ho gaya | Branch up to date thi |
| 1. COMPARISON.md + comparison.csv, baseline reproduce | Ruka hua | Files nahi milin, inputs missing hain (neeche) |
| 2. CIC2018 Wed label audit | Sirf script likhi | `model/xgb_study/audit_unseen_labels.py` kabhi run nahi hui, is ka koi output nahi |
| 3. Leaky features drop | Shuru nahi | Sirf feature list dekhi |
| 4. Real+aug+Scapy training | Shuru nahi | |
| 5. Leave-one-dataset-out | Shuru nahi | |
| 6. XGB + autoencoder | Shuru nahi | |
| 7. Per-capture comparison | Shuru nahi | |
| summary.md | Nahi bani | Dikhane ke liye koi result nahi |

## Saved metrics aur models

- `model/neural/` aur `model/base/` mein koi `.ubj`, `.pt`, `.joblib`, `comparison.csv`, `COMPARISON.md` ya `*_metrics.json` nahi mila.
- `model/neural/output/` mein sirf `audit/` hai. `generalization_combined/` aur `main/` nahi hain, `model/base/output/` bhi nahi.
- `model/xgb_study/output/` nahi bana.
- Baseline numbers (test 99.43/90.04/0.779, unseen 71.39/52.78/5.955) sirf task brief se aaye hain. In ki source files yahan nahi hain, is liye yeh **verified nahi**.
- Sirf arithmetic check hua: split counts ke saath P, R aur FPR aapas mein milte hain (unseen FP approx 51.9k, test FP approx 20.8k). Yeh consistency hai, reproduction nahi.
- Maujood inputs: `model/general/features/` (legacy encoded features + preprocessor), `model/general_train/` (Scapy). Yeh is kaam ne nahi badle.

## Rukawatein

1. **COMPARISON.md aur comparison.csv:** kisi git ref par nahi, aur searched local folders mein bhi nahi. `combined.py` inhein `output/generalization_combined/` mein banata hai, jo is machine par nahi hai.
2. **Exact baseline input:** `reliable_log_bytes` ko cleaned parquets aur original ToN CSVs chahiye. `FYDP_DATA_ROOT` (`C:/Materials/FYDP - Datasets`) maujood nahi, `outputs/cleaning*` bhi nahi. Legacy features par XGB ek alag baseline hoga, kyun ke ToN masking nahi hogi aur [-10, 10] clip ka asar bhi badlega.
3. **Paths:** `data.py` features `data/preProcessing/outputs/general/features` se aur Scapy `data/scapy/output` se parhta hai, jabke files `model/general*` mein hain.
4. **RAM:** 15.6 GB total, check ke waqt 2.1 GB free. `tree_baseline.py` ko start par 6 GB free chahiye.
5. **Environment:** `model/xgb_study/.venv` Python 3.12 par hai magar khali hai (0 packages). `xgboost==3.4.1` ko Python 3.12+ chahiye. Install wala command reject hua tha, phir bhi venv 3.12 dikh raha hai, aur is ki wajah confirm nahi hui.

## Faisle jo baqi hain

1. Teammate se `generalization_combined/` aur cleaned data milega, ya legacy features par naya baseline banayen?
2. "HIKARI2022 workflow" kya hai? Repo mein is naam ka kuch nahi, sirf HIKARI-2021 dataset hai. Abhi tak yeh sirf R+A+S samjha gaya hai.
3. Step 2 ko unseen ka label audit manzoor hai? Plan yeh tha: koi model score nahi, koi label edit nahi, aur agar labels ghalat niklen to metrics dono label sets par report hon.

## Plan par notes

- Step 3: IP, TTL aur timestamps 65 predictors mein pehle se nahi hain. Sirf `src_port` aur `dst_port` (+ un ke missing indicators) hatane wale hain. 30 missingness indicators bhi dataset fingerprint ho sakte hain; yeh abhi test nahi hua, is liye alag ablation banta hai.
- Rule 1: unseen ke per-capture results pehle hi is plan ko shape kar chuke hain. Summary mein yeh likhna hoga, aur unseen ko sirf ek baar final eval ke liye chalana hoga.
- Step 5: time estimate abhi nahi hai, kyun ke koi timing pilot nahi chala. Lambi training se pehle estimate dena baqi hai.
