# XGBoost unseen generalization: summary

**Nateeja: goal poora nahi hua.** Unseen par target P, R >=85-90% aur FPR <=1% tha. Final model ka unseen P 71.71, R 54.71, FPR 6.08 hai, jo baseline se bas thora behtar hai. In features aur labels par yeh goal poora hona mujhe mumkin nahi lagta, aur iski sab se bari wajah CIC18 Wed capture hai.

Final model: XGBoost, R+A+S, legacy `no_missing` (35 features), `scale_pos_weight` 0.76, `colsample_bytree` 0.5, koi autoencoder nahi, threshold validation se (pooled benign FPR <=1%), seed 42, GPU.

## Final model: har split aur capture

| Split / capture | Rows | Attacks | P | R | F1 | FPR | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 6,702,074 | 4,207,183 | 99.39 | 91.46 | 95.26 | 0.95 | .9955 |
| **Test** | 6,702,720 | 4,028,503 | 99.42 | 91.37 | 95.23 | 0.80 | .9952 |
| Test: CIC-IDS2017 | 355,051 | 53,730 | 97.13 | 96.72 | 96.92 | 0.51 | .9990 |
| Test: CSE-CIC-IDS2018 | 2,236,901 | 242,803 | 96.65 | 94.32 | 95.47 | 0.40 | .9922 |
| Test: DAPT2020 | 12,741 | 3,372 | 98.46 | 85.56 | 91.56 | 0.48 | .9949 |
| Test: HIKARI-2021 | 81,626 | 5,542 | 44.10 | 44.21 | 44.16 | 4.08 | .9328 |
| Test: LITNET-2020 (sirf attacks) | 773,679 | 773,679 | 100 | 100 | 100 | n/a | n/a |
| Test: ToN-IoT | 3,021,961 | 2,920,612 | 99.98 | 88.82 | 94.07 | 0.51 | .9964 |
| Test: UWF-Zeek | 220,761 | 28,765 | 76.57 | 92.74 | 83.88 | 4.25 | .9785 |
| **Unseen** | 1,117,007 | 245,430 | 71.71 | 54.71 | 62.07 | 6.08 | .8756 |
| Unseen: UWF Sum25-2 | 93,251 | 46,580 | 99.79 | 99.93 | 99.86 | 0.21 | 1.0000 |
| Unseen: CIC17 Fri DDoS | 225,743 | 128,027 | 99.20 | 63.81 | 77.67 | 0.67 | .9894 |
| Unseen: CIC17 Fri Morning (bot) | 191,031 | 1,966 | 0.14 | 0.05 | 0.07 | 0.39 | .8552 |
| Unseen: CIC18 Wed | 606,982 | 68,857 | 10.49 | 8.76 | 9.55 | 9.57 | .5029 |

## Tamam runs: unseen

Sab thresholds validation se frozen hain. P, R, F1 aur FPR pooled unseen ke hain; do aakhri columns capture ki recall hain.

| Run | Recipe, features | P | R | F1 | FPR | AUROC | DDoS R | Wed R |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Final** | R+A+S, `no_missing`, 0.76, col 0.5 | 71.71 | 54.71 | 62.07 | 6.08 | .8756 | 63.81 | 8.76 |
| `baseline_legacy_R_rowstep2` | R, `all` | 71.36 | 53.71 | 61.29 | 6.07 | .8724 | 61.65 | 9.20 |
| `ablation_no_missing` | R, `no_missing` | 71.13 | 53.70 | 61.19 | 6.14 | .8682 | 61.77 | 8.91 |
| `ablation_no_ports` | R, `no_ports` | 73.90 | 53.51 | 62.07 | 5.32 | .8450 | 61.80 | 8.18 |
| `ablation_no_ports_no_missing` | R, dono hate | 73.81 | 52.64 | 61.45 | 5.26 | .8166 | 60.12 | 8.21 |
| `rAS_all` | R+A+S, `all` | 70.80 | 54.18 | 61.39 | 6.29 | .8741 | 62.41 | 9.46 |
| `rAS_all_spw076` | + weight 0.76 | 71.23 | 54.40 | 61.69 | 6.19 | .8664 | 63.00 | 9.15 |
| `rAS_all_spw150` | + weight 1.5 | 71.27 | 53.45 | 61.09 | 6.07 | .8722 | 61.29 | 8.92 |
| `rAS_no_missing` | R+A+S, `no_missing` | 71.40 | 56.11 | 62.84 | 6.33 | .8792 | 66.26 | 9.19 |
| `mlp_rAS_no_missing` | MLP, R+A+S, `no_missing` | 72.91 | 53.64 | 61.81 | 5.61 | .8445 | 62.96 | 8.66 |

`rAS_no_missing` ka unseen F1 sab se zyada hai, magar model ab badla nahi gaya, kyun ke yeh unseen dekh kar chunna leakage hota. Runs ke darmiyan farq bohat kam hai.

Baseline brief ke numbers ke qareeb aaya: unseen 71.36/53.71/6.07 (brief: 71.39/52.78/5.955), test 99.42/90.44/0.79 (brief: 99.43/90.04/0.779). Brief ki source files yahan nahi hain, aur yeh run legacy features aur aadhi training rows par hai.

## Kya kaam kiya

- **R+A+S aur `no_missing`:** unseen par thora faida (F1 61.29 se 62.07; recall +1 point). Yeh farq itna kam hai ke isay pakka sudhaar nahi kehna chahiye.
- **Label audit:** CIC18 Wed 97% unseen false alarms ka source nikla (52,982 mein se 51,500). Is capture ko nikal kar hisaab karein to baqi teen ka P 98.86, R 72.63, FPR 0.44 hai. Yeh sirf masle ki jagah dikhata hai; capture hatane ka result nahi.
- **Leave-one-dataset-out:** is ne dikhaya ke asal kamzori dataset shift hai. Validation macro F1 ~0.87, jabke naye dataset par mean F1 ~0.25.

## Kya kaam nahi kiya

- **Ports hatana:** FPR sirf 6.07 se 5.32 tak aaya, AUROC giri, aur test recall 90.44 se 69.42 ho gayi.
- **Class weights aur regularization:** unseen ya LODO par koi khaas farq nahi. Kam depth se FPR aur recall dono girte hain.
- **XGB + autoencoder (OR rule):** LODO par mean FPR 8.89 se 26.64 ho gaya, aur HIKARI-2021 par AE ne har row flag ki. Is liye unseen tak nahi gaya.
- **MLP:** XGBoost se behtar nahi. Test recall 78.57, jabke final XGB ki 91.37 (MLP ne har 4th row par train kiya).

## Har capture ka masla

- **CIC18 Wed:** AUROC ~.50 har model par, yani ranking random jitni hai. Audit ke mutabiq 24.66% attack rows ke exact feature vectors benign rows mein bhi hain, aur 1% FPR par recall ki upper limit 84.07% hai. Time-window labelling ka ishara hai, magar IP columns khali hain, is liye yeh sabit nahi.
- **CIC17 bot:** 1,966 mein se sirf 1 attack pakra. AUROC .8552 hai, yani kuch ranking maujood hai, magar frozen threshold par recall almost zero hai.
- **CIC17 DDoS:** AUROC .9894 magar recall 63.81. Yahan ranking achhi hai; lagta hai threshold is capture ke liye sakht hai, magar yeh test nahi hua.

## Results padhte waqt yaad rakhein

- Sab XGBoost runs har 2nd training row par hain, full data par nahi; RAM kam thi. Features legacy hain, `reliable_log_bytes` nahi.
- Test aur unseen ek hi baar score hue, `selection.json` ke baad. Magar brief ke per-capture numbers aur label audit ne plan ko pehle hi shape kiya tha, is liye unseen bilkul andekha nahi tha.
- Unseen ab istemal ho chuka hai. Aage tuning ke liye naya holdout chahiye.
- LODO mein preprocessor aur bin edges ne held-out dataset dekha tha. `col05` kai settings mein se 6 folds par chuna gaya, aur final eval mein bhi base se behtar sabit nahi hua.
- Pichhle audit ne train, validation aur test ke darmiyan 1,061 exact-identity pairs dhoondhe the, is liye test numbers thore optimistic ho sakte hain.
- Numbers saved outputs se hain: `output/final_eval/results.csv`, `selection.json`, `output/lodo/`, `output/lodo_ae/`.

## Agle steps

1. **CIC18 Wed ke labels:** raw capture se attacker aur victim hosts ke hisaab se check karein. Yeh sab se bara faida de sakta hai.
2. **Teammate ka data:** `reliable_log_bytes` baseline milne par same comparison.
3. **Naye network par calibration:** thore se benign data se threshold set karna. DDoS aur HIKARI-2021 par AUROC threshold se kaafi behtar hai. Is ke liye naya holdout chahiye.
4. **Bot aur low-rate attacks:** training mein in families aur features ko alag se dekhna.
5. **Full data run:** zyada RAM wali machine par, tab hi jab upar wale steps se faida dikhe.
