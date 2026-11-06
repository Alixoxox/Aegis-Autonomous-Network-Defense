# XGBoost unseen-generalization study: progress

Status: **chal raha hai, 2026-11-05.** Branch `feature/base-model`. Legacy R baseline ka full run low memory par ruk gaya tha. User ne external memory (Option A) chuni, magar woh is Windows setup par GPU par nahi chali, kyun ke `cupy` chahiye. Is liye tay shuda fallback Option B: aadhi training rows, validation poori. Pehli koshish `baseline_legacy_R_half` (`--stride 2`) **reject** hai: 68 mein se 11 source/label/family groups poore ghayab hue aur patience 20 ne round 70 par underfit model rok diya. Is ke metrics report nahi karne. `baseline_legacy_R_rowstep2` complete hai: har 2nd row (`--row-step 2`), poore 300 rounds (`--patience 300`), best round validation par (271). Step 3 ke teen ablations complete hain (2026-11-06). `ablation_no_ports` round 293 par low memory se ruka tha aur round 290 ke checkpoint se resume hua; is liye us ki `history.jsonl` mein rounds 291-293 do baar hain. Step 4: `rAS_all` complete hai. `rAS_no_missing` isi process mein chal raha hai (10:49 se matrix bana raha hai); PC 10:56 par sleep mein gaya aur process bach gaya, is liye koi resume nahi kiya. Kisi run ko `completed.json` likhi hone par hi complete maanein.

## User ke faisle

- Baseline legacy features par: `model/general/features`, profile `legacy`, seed 42.
- "HIKARI2022 workflow" ka matlab sirf R+A+S.
- CIC2018 Wed label audit manzoor, bina model scores ke aur bina label edit kiye.
- XGBoost `device="cuda"`, MLP torch CUDA. CUDA fail ho to user ko batana hai, CPU par nahi jana.
- Teammate ka data milne par `reliable_log_bytes` baseline se compare karna hai.

## Steps

| Step | Status | Note |
| --- | --- | --- |
| Environment | Ho gaya | `model/xgb_study/.venv`: Python 3.12, xgboost 3.4.1, torch 2.10.0+cu130 |
| CUDA check | Ho gaya | `output/gpu_check.json`: dono ne GPU par kaam kiya |
| 1. Baseline reproduce | Ho gaya, farq ke saath | `baseline_legacy_R_rowstep2`: aadhi training rows, legacy features, 300 rounds. COMPARISON.md nahi mili, is liye brief ke numbers se seedha compare nahi hota. Test aur unseen abhi nahi parhe |
| 2. CIC2018 Wed label audit | Ho gaya | Neeche dekhein |
| 3. Leaky features drop | Validation ho gaya | Neeche table. Feature set ka faisla Step 5 se hoga |
| 4. R+A+S, class weights | Chal raha hai | `rAS_all`, `rAS_no_missing` pehle; `scale_pos_weight` un ke baad |
| 5. Leave-one-dataset-out | Baqi | Script likhni hai |
| 6. XGB + autoencoder | Baqi | Script aur GPU timing baqi |
| 7. Per-capture comparison | Baqi | Final eval script likhni hai |
| summary.md | Baqi | |

## Step 2: CIC2018 Wed label audit

Output: `model/xgb_study/output/label_audit/`. Koi model score nahi parha, koi label nahi badla. Yeh sab sirf is ek capture ke baare mein hai.

- Rows: 606,982 (68,857 attack, 538,125 benign).
- 9,515 exact 65-feature vectors dono labels mein aate hain: 24.66% attack rows aur 7.55% benign rows in mein hain.
- **Recall ki upper limit:** agar koi model is capture ke exact vectors yaad bhi kar le, to FPR 0% par 75.3%, 1% par 84.07% aur 5% par 96.5%. Yeh sirf labels aur features se nikli limit hai, kisi model ka result nahi.
- Is liye is capture par 1% FPR ke saath 85-90% recall in features aur labels par possible nahi.
- Tamam attacks do windows mein hain, jo bilkul round minutes par shuru aur khatam hote hain: 01:42:00-02:39:59 aur 10:50:00-12:04:59. Windows ke andar 32.7% rows attack hain. Yeh time-window labelling ki taraf ishara karta hai, magar sabit nahi karta.
- Is file mein `src_ip` aur `dst_ip` 100% null hain, is liye attacker aur victim hosts ke hisaab se labels check nahi ho sakte. Us ke liye raw capture chahiye.

## Step 3: feature ablation (sirf validation)

Recipe R, legacy, har 2nd training row, poori validation, 300 rounds, threshold pooled benign FPR <=1% par. Test aur unseen nahi parhe.

| Run | Best round | Macro F1 | Macro recall | Pooled R | Pooled FPR | Pooled AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_legacy_R_rowstep2` | 271 | 0.8595 | 0.8448 | 91.34 | 0.92 | 0.9950 |
| `ablation_no_missing` | 300 | 0.8678 | 0.8687 | 93.12 | 0.96 | 0.9957 |
| `ablation_no_ports` | 253 | 0.7417 | 0.6718 | 71.20 | 1.00 | 0.9889 |
| `ablation_no_ports_no_missing` | 289 | 0.7526 | 0.6860 | 74.16 | 0.99 | 0.9901 |

AUROC per dataset (threshold se azaad):

| Dataset | Baseline | no_missing | no_ports | no_ports_no_missing |
| --- | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | .9993 | .9993 | .9937 | .9944 |
| CSE-CIC-IDS2018 | .9965 | .9968 | .9885 | .9893 |
| DAPT2020 | .9863 | .9908 | .9374 | .9521 |
| HIKARI-2021 | .8940 | .8962 | .9277 | .9299 |
| ToN-IoT | .9951 | .9966 | .9727 | .9747 |
| UWF-Zeek | .9774 | .9776 | .9774 | .9783 |

- Missing indicators hatane se validation par nuqsan nahi hua, balke thora faida hua. `no_missing` round 300 par bhi barh raha tha, is liye 300 rounds us ke liye kam ho sakte hain.
- Ports hatane se validation par bara nuqsan hua (macro F1 0.86 se 0.74), magar HIKARI-2021 ki AUROC behtar hui. Yeh ek hi threshold par hai aur leaky feature validation par faida dikha sakta hai, is liye is se yeh nahi kaha ja sakta ke unseen par kya hoga.
- `protocol_udp` har run mein top gain par hai. `no_ports` mein missing indicators us ke baad aate hain, yani ports hatane se model un par aur tik gaya.
- `no_missing` fingerprint poora nahi hatata: mean-imputed constants baqi hain.

## Step 4: R+A+S (sirf validation)

`rAS_all`: legacy, `all` features, har 2nd row (17,925,534 rows, 98 mein se 0 groups ghayab), 300 rounds, best round 297, threshold 1.53533, GPU peak 2,303 MiB. Matrix 1,172 s, training 461 s.

Pooled P 99.38, R 92.79, F1 95.97, FPR 0.98, AUROC 0.9956; macro F1 0.8673, macro recall 0.8731 (recipe R baseline: 0.8595, 0.8448).

| Dataset | P | R | F1 | FPR | AUROC | Baseline R ka FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | 97.86 | 96.88 | 97.37 | 0.40 | .9993 | 0.25 |
| CSE-CIC-IDS2018 | 96.79 | 94.11 | 95.43 | 0.72 | .9964 | 0.68 |
| DAPT2020 | 87.10 | 91.67 | 89.33 | 4.89 | .9853 | 1.10 |
| HIKARI-2021 | 38.22 | 44.74 | 41.22 | 5.27 | .9006 | 4.59 |
| LITNET-2020 | 100 | 100.00 | 100.00 | n/a | n/a | n/a |
| ToN-IoT | 99.98 | 90.70 | 95.11 | 0.62 | .9961 | 0.74 |
| UWF-Zeek | 84.67 | 93.06 | 88.66 | 2.63 | .9760 | 2.86 |

Macro F1 barha, magar DAPT2020 ka FPR 1.10 se 4.89 ho gaya aur HIKARI-2021 ab bhi kamzor hai. Yeh sirf validation hai. Macro F1 ka farq ek threshold par hai, is liye `no_missing` aur `scale_pos_weight` ke runs ke baghair recipe ka faisla nahi.

## Timing pilots (quality ke numbers nahi)

Recipe R+A+S, GPU. Output: `output/pilot_stride10.json`, `output/pilot_stride3.json`.

| Slice | Train rows | Matrix build | s/round | GPU peak | RAM peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Har 10th row group | 3.66M | 69 s | 0.045 | 551 MiB | 1.10 GiB |
| Har 3rd row group | 12.02M | 254 s | 0.139 | 1,451 MiB | 2.57 GiB |

Full-data estimate (extrapolation): matrix ~14 min, GPU ~4 GB, RAM ~7 GiB, ek run ~25 min tak.

## Saved models aur metrics

- `output/runs/smoke_stride50/`: sirf pipeline test (12 rounds, chhota slice). Is ke metrics report nahi karne.
- `output/runs/baseline_legacy_R/`: sirf `run.json` hai. Koi model ya metric nahi; low memory par ruk gaya tha.
- `output/runs/baseline_legacy_R_half/`: **reject**. Metrics report nahi karne (upar status dekhein).
- `output/runs/baseline_legacy_R_rowstep2/`: `best.ubj`, `completed.json`, `validation_by_dataset.csv`, `feature_importance.csv`, `training_slice_coverage.csv`. Validation pooled (threshold validation par): P 99.40, R 91.34, F1 95.20, FPR 0.92, AUROC 0.9950. Macro F1 0.8595, HIKARI-2021 sab se kamzor (F1 40.96). Yeh unseen ka andaza nahi. Macro F1 round 300 tak barh raha tha.
- Ek run ka asal time: ~17 min (matrix 770 s, 300 rounds 251 s), GPU peak 2,267 MiB.
- Test aur unseen par kisi naye model ka koi score nahi bana.
- Brief ke baseline numbers (test 99.43/90.04/0.779, unseen 71.39/52.78/5.955) ki source files yahan nahi hain, is liye woh verified nahi. Sirf split counts ke saath arithmetic milti hai.

## Resume karne ka tareeqa

Same `--name` aur same settings ke saath dobara chalayen; `train.py` `last.ubj` se resume karta hai. Matrix phir bhi dobara banegi.

```powershell
& model\xgb_study\.venv\Scripts\python.exe -m model.xgb_study.train --name baseline_legacy_R --recipe R --features all
```

## Dhyan rakhne wali baatein

- Rule 1: unseen ke per-capture numbers pehle hi is plan ko shape kar chuke hain, aur label audit ne bhi unseen ka metadata parha. Summary mein yeh likhna hoga. Scores ke liye test aur unseen sirf final eval mein, ek baar.
- Step 3: IP, TTL aur timestamps 65 predictors mein pehle se nahi hain. Sirf ports hatane hain. 30 missingness indicators ka alag ablation hoga (`no_missing`).
- Step 5: preprocessor sab training datasets par fit hua hai, is liye LODO poori tarah clean nahi. Trees scaling se zyada asar nahi lete, magar imputation aur clip par yeh asar reh sakta hai.
- Pichhle PROTECTA audit ne train, validation aur test ke darmiyan 1,061 exact-identity pairs dhoondhe the (`model/runs/`, doosri branch ka kaam). Test ke results isi caveat ke saath report hon.
- `model/xgb_study/.venv` aur `model/.cache/uv-python` ko commit nahi karna. `git add -A` mat chalana, kyun ke is branch par data folders ignored nahi hain.
- Venv Python 3.12 is liye hai ke reject hua install command reject hone se pehle kuch had tak chal chuka tha; us ka Python `model/.cache/uv-python` mein hai.
