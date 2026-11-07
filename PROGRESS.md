# XGBoost unseen-generalization study: progress

Status: **chal raha hai, 2026-11-05.** Branch `feature/base-model`. Legacy R baseline ka full run low memory par ruk gaya tha. User ne external memory (Option A) chuni, magar woh is Windows setup par GPU par nahi chali, kyun ke `cupy` chahiye. Is liye tay shuda fallback Option B: aadhi training rows, validation poori. Pehli koshish `baseline_legacy_R_half` (`--stride 2`) **reject** hai: 68 mein se 11 source/label/family groups poore ghayab hue aur patience 20 ne round 70 par underfit model rok diya. Is ke metrics report nahi karne. `baseline_legacy_R_rowstep2` complete hai: har 2nd row (`--row-step 2`), poore 300 rounds (`--patience 300`), best round validation par (271). Step 3 ke teen ablations complete hain (2026-11-06). `ablation_no_ports` round 293 par low memory se ruka tha aur round 290 ke checkpoint se resume hua; is liye us ki `history.jsonl` mein rounds 291-293 do baar hain. **Tamam steps complete, 2026-11-06. Goal poora nahi hua; results `model/xgb_study/summary.md` mein.** Teammate ke data se comparison baqi hai. Test aur unseen ek baar score ho chuke hain (`output/final_eval/`), is liye aage tuning ke liye naya holdout chahiye. `output/lodo/` mein `_smoke` wale folders sirf test hain. Kisi run ko `completed.json` likhi hone par hi complete maanein.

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
| 1. Baseline reproduce | Ho gaya, farq ke saath | `baseline_legacy_R_rowstep2`: aadhi training rows, legacy features, 300 rounds. COMPARISON.md nahi mili, is liye brief ke numbers se seedha compare nahi hota |
| 2. CIC2018 Wed label audit | Ho gaya | Neeche dekhein |
| 3. Leaky features drop | Validation ho gaya | Neeche table. Feature set ka faisla Step 5 se hoga |
| 4. R+A+S, class weights | Validation ho gaya | Neeche table. Faisla Step 5 se hoga |
| 5. Leave-one-dataset-out | Ho gaya | Neeche. Final: `no_missing`, weight 0.76, colsample 0.5 |
| 6. XGB + autoencoder | Ho gaya | OR rule rad |
| 7. Per-capture comparison | Ho gaya | `final_eval.py`, 10 runs |
| summary.md | Ho gaya | `model/xgb_study/summary.md` |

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

Macro F1 barha, magar DAPT2020 ka FPR 1.10 se 4.89 ho gaya aur HIKARI-2021 ab bhi kamzor hai. Yeh sirf validation hai.

`rAS_no_missing`: 35 features, best round 293, threshold 1.52100, GPU peak 1,685 MiB, training 238 s. `matrix_seconds` 27,516 mein PC ki sleep bhi shamil hai, is liye yeh timing ke liye istemal nahi karna.

Pooled P 99.38, R 92.49, F1 95.81, FPR 0.97, AUROC 0.9956; macro F1 0.8668, macro recall 0.8745.

| Dataset | P | R | F1 | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | 97.64 | 97.64 | 97.64 | 0.45 | .9992 |
| CSE-CIC-IDS2018 | 96.82 | 92.88 | 94.81 | 0.70 | .9965 |
| DAPT2020 | 84.21 | 93.92 | 88.80 | 6.34 | .9838 |
| HIKARI-2021 | 40.08 | 43.95 | 41.92 | 4.79 | .8964 |
| LITNET-2020 | 100 | 100.00 | 100.00 | n/a | n/a |
| ToN-IoT | 99.98 | 90.43 | 94.96 | 0.59 | .9962 |
| UWF-Zeek | 84.41 | 93.32 | 88.64 | 2.69 | .9822 |

Macro F1: R `no_missing` 0.8678, `rAS_all` 0.8673, `rAS_no_missing` 0.8668. Yeh farq itna kam hai ke validation par in mein koi wazeh winner nahi; R+A+S ka DAPT2020 FPR R se zyada hai.

`scale_pos_weight` (R+A+S, `all`, 300 rounds). Weights ke baad benign/attack ratio 0.76 hai, kyun ke LITNET mein sirf attacks hain.

| Run | Weight | Best round | Macro F1 | Macro recall | Pooled R | Pooled FPR | AUROC | DAPT FPR | HIKARI F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rAS_all_spw076` | 0.76 | 300 | 0.8687 | 0.8758 | 93.11 | 0.97 | 0.9956 | 5.52 | 41.53 |
| `rAS_all` | 1.0 | 297 | 0.8673 | 0.8731 | 92.79 | 0.98 | 0.9956 | 4.89 | 41.22 |
| `rAS_all_spw150` | 1.5 | 266 | 0.8588 | 0.8605 | 91.64 | 0.96 | 0.9951 | 5.35 | 40.62 |

0.76 validation par thora behtar hai, magar round 300 par ab bhi barh raha tha. Ek run ka time ~18 min (matrix ~13.5 min, training ~4.5 min).

## Step 5: leave-one-dataset-out

- Sirf train aur validation. Test aur unseen nahi parhe.
- Har fold mein ek dataset ki training rows ka weight 0 hota hai (A rows samet). Script label flip se check karti hai ke yeh rows training par asar nahi dalti.
- Best round aur thresholds baqi datasets ki validation se aate hain; phir held-out dataset ki validation score hoti hai. FPR budgets: 1%, 0.5%, 0.2%, 0.1%.
- Folds: CIC-IDS2017, CSE-CIC-IDS2018, DAPT2020, HIKARI-2021, ToN-IoT, UWF-Zeek. LITNET-2020 (sirf attacks) aur UNSW-CIC2024 (validation rows nahi) kabhi held out nahi hote. Scapy har fold mein hai.
- Caveats: preprocessor aur matrix ke bin edges ne held-out dataset dekha hai, aur round 10-10 ke interval par chuna jata hai. Is liye yeh asal unseen capture se kam sakht hai.
- Row alignment alag se check hui: poore columns ke saath dataset codes 17,925,534 rows par match hue.

Feature sets, R+A+S, `spw 0.76`, threshold budget 1%, 6 folds ka mean (`output/lodo/summary.csv`, `folds.csv`):

| Features | Mean F1 | Mean R | Mean P | Mean FPR | Max FPR | Mean AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 0.2317 | 19.55 | 52.33 | 9.67 | 39.06 | 0.7339 |
| `no_missing` | 0.2511 | 20.62 | 44.79 | 9.63 | 35.14 | 0.7276 |
| `no_ports` | 0.1777 | 12.82 | 50.28 | 3.59 | 12.33 | 0.7042 |
| `no_ports_no_missing` | 0.1480 | 10.34 | 52.10 | 3.47 | 11.29 | 0.6655 |

Per-fold AUROC:

| Fold | `all` | `no_missing` | `no_ports` | `no_ports_no_missing` |
| --- | ---: | ---: | ---: | ---: |
| CIC-IDS2017 | .9175 | .9166 | .7592 | .7100 |
| CSE-CIC-IDS2018 | .8635 | .8426 | .8119 | .7876 |
| DAPT2020 | .6803 | .6504 | .5983 | .5896 |
| HIKARI-2021 | .5563 | .4857 | .4828 | .3570 |
| ToN-IoT | .7130 | .7387 | .7826 | .7715 |
| UWF-Zeek | .6729 | .7316 | .7904 | .7773 |

- Validation par macro F1 ~0.87 tha, magar jo dataset training mein nahi tha us par mean F1 ~0.25 aur mean recall ~20% hai. Yani asal masla dataset shift hai.
- 1% budget naye dataset par nahi tikta: mean FPR ~10% (`all`, `no_missing`), ToN-IoT par 35-39%. Sakht budget se FPR kam hota hai magar recall aur girta hai (0.1% par mean R 2.6-3.3%, FPR 0.8-1.1%).
- Ports hatane se FPR ~3.5% tak aaya, magar recall bhi gira aur mean AUROC kam hui. ToN-IoT aur UWF-Zeek par AUROC barhi, CIC-IDS2017 par kaafi giri. Is liye ports hatana sab ke liye faida nahi.
- `all` aur `no_missing` mein wazeh winner nahi. Tuning `no_missing` par hai: kam features, kam RAM aur fingerprint kam.
- Mean F1 mein ToN-IoT zyada hai kyun ke us ki validation mein ~97% attacks hain; F1 se zyada AUROC, recall aur FPR dekhein.
- Hparam tuning (R+A+S, `no_missing`, budget 1%, 6 folds ka mean; `spw076` ka baqi settings se muqabla):

| Config | Mean F1 | Mean R | Mean P | Mean FPR | Max FPR | Mean AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `col05` (colsample 0.5) | 0.2723 | 22.46 | 61.15 | 8.89 | 37.50 | 0.7263 |
| `spw100` (weight 1.0) | 0.2630 | 22.27 | 55.24 | 9.95 | 40.36 | 0.6689 |
| `spw076` (base) | 0.2511 | 20.62 | 44.79 | 9.63 | 35.14 | 0.7276 |
| `mcw1000` | 0.2384 | 18.73 | 52.79 | 9.21 | 36.94 | 0.6911 |
| `lambda20` | 0.2367 | 18.89 | 46.45 | 10.21 | 42.81 | 0.6962 |
| `strong` | 0.1947 | 14.14 | 57.54 | 6.85 | 28.33 | 0.7153 |
| `depth4` | 0.1764 | 12.90 | 54.54 | 5.48 | 19.97 | 0.7124 |
| `depth3` | 0.1472 | 9.34 | 47.47 | 5.93 | 23.75 | 0.7155 |

  Regularization se generalization ka gap band nahi hua: kam depth se FPR kam hota hai magar recall bhi girti hai. `col05` sab se upar hai, magar farq kam hai aur 6 folds par kai settings mein se chuna gaya hai, is liye yeh pakka winner nahi.
- `lodo.py` ki pehli koshish RAM guard par ruki thi; dataset naam `uint8` codes par laane ke baad chali. `all` par matrix ke baad 2.49 GiB RAM bachi.

## Step 6: XGB + autoencoder (sirf train aur validation)

`ae_lodo.py`: har fold ka apna AE (repo architecture, benign real rows, har 8th row, 10 epochs, torch CUDA, ~20 s). Base XGB `col05`. Flag agar XGB ya AE fire kare. 1% budget dono mein baanta, inner validation par.

| XGB ka hissa | Mean F1 | Mean R | Mean P | Mean FPR | Max FPR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% (sirf XGB) | 0.2723 | 22.46 | 61.15 | 8.89 | 37.50 |
| 75% | 0.2768 | 37.23 | 35.62 | 26.64 | 100 |
| 50% | 0.2530 | 33.98 | 37.44 | 25.54 | 100 |
| 25% | 0.1989 | 29.74 | 37.31 | 23.66 | 100 |
| 0% (sirf AE) | 0.1313 | 26.30 | 28.49 | 24.67 | 100 |

AE AUROC: CIC-IDS2017 .7077, CSE-CIC-IDS2018 .6287, DAPT2020 .3555, HIKARI-2021 .8031, ToN-IoT .6346, UWF-Zeek .6812 (mean .6351; XGB mean .7263).

- **Rad.** HIKARI-2021 par AE ne har row flag ki (FPR 100%). CIC-IDS2017 par recall 19 se ~40% hui, magar baqi folds par faida nahi ya nuqsan hai.
- Is ek OR rule ke baare mein hai. HIKARI-2021 par AE ki AUROC .80 hai, XGB .48 se behtar, magar threshold doosre datasets se nahi aata.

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
- Test aur unseen sirf `final_eval.py` mein score hue: 10 frozen runs, ek baar, `selection.json` ke baad. Baqi steps ne inhen nahi parha.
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
