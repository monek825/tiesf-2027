# Defense Guide: How to Present Our Research to the Judges

Read this out loud together. Short sentences. If you do not know something, say so. Honest is better than impressive.

---

## 1. The research in 60 seconds

**Problem.** Jakarta and Karawang are hot, humid and often polluted. People plan their day around heat and air quality. A good forecast for tomorrow could help.

**Question.** Can a computer forecast tomorrow's PM2.5 (tiny dust particles) and wet-bulb temperature (humid heat)? And does adding physics formulas make the forecast better?

**Method.** We used three years of hourly data (Dec 2023 to Dec 2026) for two places. We built four models: copy-yesterday, Random Forest, XGBoost, and XGBoost with four physics features. We tested them on data they had never seen, in four time blocks, with strict rules so no future information leaks in.

**Answer.**
- Random Forest was the best model.
- Physics features did not help in general. Only one case improved a little: Karawang PM2.5, by 1.2 %.
- ML beats copy-yesterday on average, but it misses the extreme days.
- The PM2.5 data comes from a computer model (CAMS), not from sensors.

One sentence to finish: "A careful test showed that physics did not add much, and we can explain why."

---

## 2. Key concepts explained simply

**PM2.5.** Particles in the air smaller than 2.5 micrometres. A human hair is about 30 times thicker. They go deep into the lungs. We measure them in micrograms per cubic metre (µg/m³).

**Wet-bulb temperature (Tw).** Imagine a thermometer wrapped in a wet cloth, in moving air. Water evaporates and cools it. In dry air it cools a lot. In humid air it cools very little. So Tw tells us how well sweat can cool a person. High Tw means the body cannot cool itself well.

**Wet-bulb vs WBGT vs heat index.**
- Heat index: air temperature plus humidity, "how hot it feels". It was made for hot, drier places and is less reliable in very humid air.
- WBGT: wet-bulb plus sun radiation plus a black-globe reading. It needs more instruments and more data.
- Wet-bulb: only temperature and humidity, but it is built on the physics of evaporation. In the humid tropics, humidity is the main problem, so wet-bulb fits well. We also have it in our dataset.

**24-hour-ahead forecast.** At a given hour we predict the value exactly 24 hours later. We only use information from now and before.

**Persistence baseline.** The simplest forecast: "tomorrow at this hour will be the same as now." It is our reference. If a fancy model cannot beat it, the model is not useful.

**Random Forest.** Many decision trees, each trained on a random part of the data. Each tree votes. The average of all votes is the forecast. Think of asking 300 friends and averaging their answers.

**XGBoost.** Also many trees, but built one after another. Each new tree fixes the mistakes of the earlier ones. Think of a student who studies the questions they got wrong.

**Physics-informed features.** Extra numbers that we calculate from weather using physics formulas, then give to the model. We did this for four ideas. Our hope: the model learns faster if we hand it useful physics.
1. **Stull wet-bulb.** An equation that turns temperature and humidity into wet-bulb temperature. Why it could matter: wet-bulb is our heat target, and its recent maximum and average may help. It is an empirical fit (fitted to data), not a pure law. Warning: our dataset already contains a wet-bulb column that uses the same formula, so this adds little that is new.
2. **VPD (vapour pressure deficit).** How much more water the air could still hold. In words: saturation vapour pressure at that temperature times (1 minus relative humidity). Why it could matter: it describes how dry the air is, which links to evaporation and weather mixing. It is also nearly the same as information the model already has.
3. **Stagnation / ventilation coefficient.** Ventilation = height of the mixing layer (boundary-layer height) times wind speed. Low ventilation means pollution is trapped near the ground, like a closed room with no fan. We also count "stagnant" hours (wind below 3.2 m/s). This is an empirical proxy: the 3.2 m/s rule was made for daily averages, and we use it hourly.
4. **Rain scavenging.** Rain washes particles out of the air. In words: each hour, the fraction of particles removed depends on rain rate raised to a power (0.79). We multiply the survival over the past 6 and 24 hours. Why it could matter: rain should lower PM2.5. This is an empirical parametrisation from a UK model, simple and ignores particle size.

**Data leakage.** When the model accidentally sees information it would not have in real life. Like a student who sees the exam answers. We forbid future weather: the model never gets tomorrow's temperature or rain. If we gave it a perfect weather forecast the score would look better but would not be honest.

**Rolling-origin validation and the 48 h embargo.** We train on the past and test on the next period, then move forward and repeat (four times). This copies real life: you only know the past. The embargo is a 48-hour gap between the last training label and the first test forecast. It stops information from slipping across the border, because weather is correlated from hour to hour.

**MAE, RMSE, R².**
- MAE (mean absolute error): the average size of the error. Easy to understand. Lower is better.
- RMSE: like MAE but big errors count more. Lower is better.
- R²: how much of the up-and-down movement the model explains. 1 is perfect, 0 is no better than the average.

**Bootstrap confidence interval.** We resample our results many times (1,000) in blocks of one week, and see how much the difference between two models moves. If the 95 % range stays above zero, the difference is probably real. If it includes zero, it may be luck.

**SHAP.** A method that shows which inputs the model leaned on most. It shows association inside the model, not cause and effect. If a feature ranks high, it does not prove it causes the result.

**CSI and POD (for extremes).** POD (probability of detection): out of all real extreme events, how many did we catch? CSI (critical success index): a score that also punishes false alarms. 1 is perfect, 0 is useless.

---

## 3. Our numbers at a glance

All values are from `outputs/RESULTS.md`. Test set: Jan 2025 to Dec 2026, 17,040 hourly forecasts per site and target. PM2.5 is in µg/m³ (CAMS-modelled). Tw is in °C.

**Overall accuracy: MAE / RMSE / R².**

| Site | Target | M1 persistence | M2 random forest | M3 XGBoost | M4 physics-XGBoost |
|---|---|---|---|---|---|
| Jakarta | PM2.5 | 16.32 / 22.48 / 0.246 | **14.31 / 19.02 / 0.460** | 15.04 / 19.80 / 0.415 | 15.09 / 19.76 / 0.417 |
| Jakarta | Tw | 0.550 / 0.709 / 0.458 | **0.502 / 0.659 / 0.533** | 0.520 / 0.683 / 0.498 | 0.523 / 0.687 / 0.492 |
| Karawang | PM2.5 | 23.60 / 34.27 / 0.474 | **20.26 / 28.89 / 0.626** | 20.78 / 29.23 / 0.618 | 20.53 / 29.13 / 0.620 |
| Karawang | Tw | 0.559 / 0.720 / 0.500 | **0.514 / 0.671 / 0.566** | 0.529 / 0.688 / 0.544 | 0.530 / 0.691 / 0.540 |

**Physics (M4) vs standard XGBoost (M3).**

| Site | Target | MAE M3 → M4 | Relative change | 95 % CI of MAE difference | Bootstrap reps where M4 is better |
|---|---|---|---|---|---|
| Jakarta | PM2.5 | 15.04 → 15.09 | -0.3 % | [-0.20, +0.16] | 40 % |
| Jakarta | Tw | 0.520 → 0.523 | -0.7 % | [-0.011, +0.003] | 12 % |
| Karawang | PM2.5 | 20.78 → 20.53 | **+1.2 %** | [+0.07, +0.44] | 99 % |
| Karawang | Tw | 0.529 → 0.530 | -0.2 % | [-0.007, +0.005] | 40 % |

**Other facts to remember (all from RESULTS.md).**
- All three ML models beat persistence in every pooled row. PM2.5 MAE is 8-14 % lower and Tw MAE 5-9 % lower.
- Random Forest beats M3 in 100 % of bootstrap resamples in each row.
- The Karawang gain is 2.4 % in the rainy season (CI [+0.20, +0.70]). There, M4 and Random Forest are tied (-0.2 %, CI [-0.40, +0.25]).
- In Jul-Dec 2026 (F4), every ML model is worse than persistence for wet-bulb at both sites.
- Extremes: for rare events (base rate 1-4 %), persistence detects about 20-26 %. ML models detect almost none (POD 0.00 to 0.05).
- Highest Tw in the data is 27.9 °C.
- Karawang/Jakarta PM2.5 ratio: 0.99 in 2024, 1.60 in 2025-26 (changes on 12 Nov 2024).
- SHAP: physics features get 7-22 % of the attributions.

---

## 4. How to present the "negative" result confidently

Say it first, say it calmly: "Physics features did not help much. Here is why that is useful."

Why a careful null result is valuable:
- Many projects only show the winner. We tested a popular idea ("add physics") fairly and report what happened.
- Same hyperparameters for M3 and M4, same rows, same folds. The only difference is the physics features. So the answer is clean.
- A "no" tells other students not to waste time on this shortcut, and where to look next.

What we learned:
- Tree models already have temperature, humidity and recent wet-bulb values. The physics formulas mostly rewrite that same information. Our dataset's own wet-bulb and VPD columns match our formulas within 0.05 °C and 0.01 kPa.
- Where physics added something new (rain and stagnation memory for PM2.5), we saw a small gain at Karawang in the rainy season. This fits the idea of rain washing particles out. It is a small, preliminary result.
- Honest limits make us more credible, not less.

Words to use: "preliminary", "small but supported", "we did not find", "consistent with". Words to avoid: "proved", "breakthrough", "significantly better" (for physics).

---

## 5. Twenty likely judge questions, with model answers

**1. Why didn't physics help?**
The models already had temperature, humidity and past wet-bulb values. Our physics features were mostly the same information written in a different form. Some, like rain and stagnation, are rough empirical proxies. The one place they helped a little was Karawang PM2.5 in the rainy season, which fits rain washing particles out of the air.

**2. Why is Random Forest better than XGBoost?**
We are not sure, and we did not test the reason. One guess: we fixed the XGBoost settings in advance and did not tune them, so they may not be the best. Random Forest averages many trees and is stable on noisy data. A tuned XGBoost might beat it. Tuning needs a separate inner validation split, which we did not do.

**3. Is your PM2.5 real sensor data?**
No. It is the CAMS global atmospheric model output, delivered by Open-Meteo, on a grid of about 45 km. So we test how well we can forecast that model, not what a sensor on the street would read. Before any health claim, it must be checked against ground monitors.

**4. Did your model cheat by seeing the future? How do you know?**
We have an automated test. It changes every raw input after a chosen time, then checks that all features at or before that time stay exactly the same. If any feature used the future, the test would fail. All features use trailing windows only, and we never give the model tomorrow's weather.

**5. Why a 48-hour embargo?**
Weather and pollution are correlated from hour to hour. A training sample just before the test period is almost a copy of a test sample. The 48-hour gap keeps the training and test sets honestly separate. A test checks that the gap holds.

**6. Is Karawang really more polluted than Jakarta?**
We cannot say that. On 12 Nov 2024 the CAMS model was upgraded. At Karawang, PM2.5 jumped from about 21 to about 234 µg/m³ within about 12 hours. Jakarta did not jump. The Karawang/Jakarta ratio was 0.99 in 2024 and 1.60 in 2025-26. We think it is a model-version artefact, not real pollution, but we did not confirm the exact cause. So "38 % more polluted" is not a real-world finding.

**7. Does this prove an urban heat island?**
No. An urban heat island needs many urban and rural stations or high-resolution land data. We have two gridded points about 47 km apart, with different distances to the coast. We cannot separate city effects from sea, terrain or model effects.

**8. Can it warn about dangerous heatwaves?**
No. Wet-bulb never went above 27.9 °C in our data, far below dangerous levels (about 31-35 °C). Also, our models miss extremes: they detect almost none of the rare high-wet-bulb hours. A heatwave warning needs a different design, for example a classifier or quantile model.

**9. Why is the model worse than persistence for wet-bulb in late 2026?**
In July 2026 there were dry-air episodes where wet-bulb fell to about 18-20 °C. These were rare in the training years (14-30 hours below 20 °C in 2026, versus 0-19 hours in earlier years). Models trained on typical conditions fail on unusual ones. This shows performance depends on the weather regime.

**10. Does SHAP prove causes?**
No. SHAP shows what the model used, which is an association. Also, when two features are nearly copies, such as our Stull wet-bulb and the dataset's wet-bulb, SHAP splits the credit between them. A high rank does not mean a feature adds new information.

**11. What would you do with more time?**
Compare against ground sensors (for example KLHK ISPU stations or OpenAQ). Build quantile or extreme-event models. Tune XGBoost with an inner validation split. Add more sites. Test with real weather forecasts as inputs, not only past data.

**12. Why wet-bulb and not heat index?**
In humid places, whether sweat can evaporate is the key problem. Wet-bulb is built on that physics and needs only temperature and humidity. Heat index was designed for hotter, drier conditions. Our data also already contains wet-bulb. WBGT would be even better for people outdoors, but it needs radiation and wind data that we did not forecast.

**13. Why these two places?**
Jakarta is a coastal metropolis. Karawang is an inland industrial area about 47 km away. They give two different settings in the same region and are both important for people and industry. We admit two sites is a small sample and we do not claim it applies everywhere.

**14. What is original in your work?**
We did not invent new models. Our contribution is a careful, fair test of whether physics-based features help a 24-hour forecast for the Jakarta area. We also added strict leakage tests, an embargo, and honest reporting of extremes and of the CAMS data jump. We also publish a negative result.

**15. How did you use AI?**
The code and analysis were produced with AI help (Claude) under our direction. We chose the question and the design, and we can explain every step. All results come from real data. Automated tests check the code, and the numbers were recomputed independently and matched.

**16. Is a 1.2 % improvement meaningful?**
Statistically it is supported: the bootstrap range is above zero and 99 % of resamples agree. Practically it is tiny, about a quarter of one µg/m³ in error. We call it preliminary. We also did not correct for multiple comparisons, so we do not oversell it.

**17. Why not deep learning (LSTM)?**
We have about 26,000 hours per site, which is small for deep networks. Tree models work well on tables like this, are faster, and are easier to explain with SHAP. Our question was about physics features, so we kept the model family simple. Deep learning is a good next step, but it would need its own tuning.

**18. How would this help Indonesia?**
Right now, it does not give a ready-to-use warning system. It gives an honest baseline: ML can beat "copy yesterday" by a modest amount, but extremes need a different approach. It also warns that gridded model PM2.5 can have jumps, which matters for anyone using such data for health decisions. A next version with ground sensors could support city alerts.

**19. Why only compare on 24 hours?**
It is a practical horizon: people plan a day ahead. We did not test other horizons. They may give different results.

**20. How do you know the result is not just luck?**
We tested on four separate time blocks across two years, used a block bootstrap, and report results for each fold and each season. Most differences between M3 and M4 include zero, which is why we say there is no general gain. The Random Forest advantage held in 100 % of resamples in every row.

---

## 6. Things NEVER to claim

- Never say we proved an urban heat island.
- Never say SHAP shows causes.
- Never say PM2.5 was sensor-observed. It is CAMS-modelled.
- Never say the physics model wins. Random Forest was best.
- Never say the heatwave early-warning works. It does not.
- Never say "Karawang is 38 % more polluted" without the 12 Nov 2024 CAMS upgrade caveat.
- Never say we tuned the models. Hyperparameters were fixed in advance.
- Never say the 1.2 % gain is general. It is one site, one target, mostly rainy season, and preliminary.

---

## 7. Team role map (suggestion)

| Role | Be ready to explain |
|---|---|
| Physics | Wet-bulb vs WBGT vs heat index. The Stull and VPD formulas. Ventilation coefficient. Why high wet-bulb matters for the human body. Why Tw never reached danger levels. |
| Chemistry / data | What PM2.5 is and where it comes from. CAMS vs sensors. The 12 Nov 2024 jump. Rain scavenging. Data source checks (the data audit). |
| Modelling | Random Forest vs XGBoost. Persistence baseline. Rolling-origin validation, embargo, leakage tests. MAE/RMSE/R², bootstrap, SHAP, CSI/POD. Why fixed hyperparameters. |
| Biology / health | Why PM2.5 and humid heat harm health. Why extremes matter more than averages. What a real warning system would need. Limits of our claims for public health. |

Everyone: learn the 60-second summary and Section 6. If a question is outside your role, pass it to your teammate: "Our modelling colleague can answer that better."

---

# PART 2: Follow-up experiments (V2 and V3): extremes and physical consistency

The full numbers are in `FINAL_HANDOFF.md`. Everything in this part is **exploratory**, because we had already looked at the 2025–26 test period before we ran these experiments.

## The follow-up question in 30 seconds
Even if physics does not improve *average* accuracy, maybe it helps during **extreme events** or makes the AI **behave more sensibly**. We tested both. The answers:
- **Extreme events:** physics did not reliably help.
- **Sensible behaviour:** physics *can* guarantee it, but only by building it into the model.
- **What helped most:** training the AI to pay extra attention to rare events.

## New ideas explained simply
- **Surge:** a sudden rise in PM2.5 (or wet-bulb) over the next 12 or 24 hours that is bigger than 90 % of the rises seen in the training data. These are the "dangerous jumps".
- **Compound hazard:** a pollution surge and a humid-heat surge at the same time.
- **Missed event / false alarm:** a surge happened but we did not warn (missed); we warned but nothing happened (false alarm). A good warning system keeps both low.
- **Three levels of physics guidance:**
  1. **Physics features (soft):** we give the AI extra inputs computed from physics formulas.
  2. **Monotone constraints:** we force the AI to respect a direction, for example "more ventilation can never increase PM2.5, all else equal".
  3. **Hard constraints:** the physics rule is built into the model's structure. For wet-bulb, the AI predicts temperature and dew point, then a formula computes wet-bulb. It *cannot* break the rule Td ≤ Tw ≤ T.
- **Physical consistency test:** a "what-if" experiment. We add 5 mm/h of rain (or stronger wind, a deeper mixing layer, a stronger inversion) to the past few hours, rebuild all the inputs, and ask the AI again. If the forecast moves the "wrong" way, that is a violation.
- **Zero by construction:** if a rule is built into the model, it *must* score 0 % violations. That tells us how the model was built. It does not show the model forecasts better.
- **Extreme-weighted training:** during training, mistakes on high-pollution hours count 5× more, so the AI pays more attention to rare events.

## Our numbers at a glance (Jakarta | Karawang)
- **Average 12-h PM2.5 error:** conventional 13.8 | 20.0. Physics models 13.7–13.8 | 19.7–19.8. This is a tie.
- **12-h PM2.5 surges missed:**
  - Conventional: 98.9 % | 46.5 %.
  - Physics features: 98.7 % | 50.4 %.
  - Hard constraints: 96.6 % | 50.4 %.
  - Mixed by site.
- **Extreme-weighted training:** cuts Jakarta's missed surges from about 99 % to about 83 %. This is bigger than any physics effect.
- **24-h wet-bulb surges missed:** conventional 86.2 % | 85.9 %; hard physics 80.5 % | 77.7 %. Better, but with about twice as many false alarms.
- **Compound pollution + heat events (24 h):** missed 94.6–100 % by every model.
- **Rain what-if test, forecasts going the wrong way:** conventional ≈5.5 %, physics features ≈15.5 %, monotone ≈12 %, hard 0 % (by construction).

## How to present this confidently
- "We asked whether physics makes AI more reliable during extremes, and we tested it fairly. Same data, same training budget, same test hours, and leakage checks."
- "Our honest answer is: not in this dataset. Physics guaranteed sensible behaviour, but it did not by itself catch more pollution surges. Training on rare events mattered more."
- "We also discovered *why*. The pollution data comes from a model (CAMS) that uses different rain than our weather data, so in our data pollution does not drop after rain. An AI that learns from data cannot be expected to follow a rule the data does not show."

## Likely judges' questions (part 2)
1. **Your physics model has 0 % violations. Isn't that better?** It is 0 % *by construction*: we built the rule into the model, so it cannot break it. It shows the model obeys our rules, not that it forecasts better. Its accuracy was about the same.
2. **So did physics help or not?** For average accuracy, no. For PM2.5 extremes, a little in Jakarta and worse in Karawang, so not reliably. For wet-bulb surges at 24 h, the hard-physics model caught more surges but raised more false alarms.
3. **Why did physics-feature models fail the rain test more often?** The training data does not show PM2.5 falling after rain. CAMS PM2.5 uses its own rain, while our models see ERA5 rain. The AI learned the data, not the textbook.
4. **Isn't forcing "more rain = less PM2.5" scientifically wrong?** Sometimes it is. Research shows light rain can raise PM2.5 and wind can bring pollution from upwind. Our hard-constrained PM2.5 model uses such universal rules, and we list that as a limitation.
5. **Why can't any model predict compound events?** They are rare (about 100 in two years at 24 h, and only 1 at 12 h), and both surges must be predicted at the same time. The models already miss most single surges.
6. **What is a false alarm ratio of 60 %?** Six out of ten warnings were not followed by a surge. Fewer misses usually means more false alarms; it is a trade-off.
7. **Are these results final?** They are exploratory, because we had already seen the test period. Confirming them needs new sites or new years. We prepared data for Cilegon and Bogor and US Embassy sensors but have not run them.
8. **What should future work do?** Validate against ground sensors, test on independent sites and years, use physics constraints only where science supports them, and combine physics with extreme-focused training.

## Things NEVER to claim (part 2)
- Physics-guided AI predicts extremes better.
- 0 % violations means a better forecast.
- Rain cleans the air in our data.
- We can warn of heatwaves or compound events.
- The V2/V3 results are confirmed or final.
