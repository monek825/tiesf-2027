# Limitations

1. **PM2.5 is modelled, not measured.**
   - The PM2.5 series is CAMS global model output, accessed through the Open-Meteo Air Quality API. It has a grid of about 0.4° (~45 km), and its native time step is 3-hourly, interpolated to hourly.
   - So the study tests how well a model can forecast the CAMS model 24 h ahead. It does not test forecasting what a sensor on the street would record.
   - Local sources such as traffic, industry and open burning are smoothed over about 2,000 km².
   - Results must be validated against ground monitors (e.g. KLHK ISPU stations, US Embassy Jakarta, or OpenAQ) before any public-health claim is made.

2. **The CAMS data changes at a model upgrade (12 Nov 2024).**
   - At the Karawang grid point, PM2.5 jumps from about 21 to about 234 µg/m³ and NO₂ from about 5 to about 95 µg/m³ within roughly 12 hours on the evening of 12 Nov 2024.
   - This coincides with the operational upgrade of the CAMS global forecasting system that day. Jakarta shows no comparable jump.
   - The Karawang/Jakarta PM2.5 ratio changes from 0.99 (2024) to 1.60 (2025–26).
   - We consider this most likely a model-version artefact (e.g. updated emission inventories), **not a real pollution change**. We did not confirm the exact cause.
   - Consequences:
     - (a) The Jakarta-vs-Karawang PM2.5 contrast mainly reflects the post-upgrade model.
     - (b) Fold F1 trains mostly on pre-upgrade Karawang data, so the training and test conditions differ.
     - (c) The pre-test P95 threshold at Karawang is not an "extreme" in the test period.

3. **The physics features overlap with the inputs the models already have.**
   - Open-Meteo's wet-bulb and VPD columns are themselves calculated with the Stull and Tetens formulas. They match ours to within 0.05 °C and 0.01 kPa.
   - Because the models already receive temperature, humidity and wet-bulb history, the current-hour Stull Tw and VPD features add almost no new information. Only their rolling and accumulated forms can add anything.
   - The wet-bulb target is itself an empirical function of the forecast temperature and humidity (Stull 2011, error about −1 to +0.65 °C). It is not a measured psychrometric wet-bulb.

4. **No urban heat island (UHI) inference.** UHI would need many urban and rural stations or high-resolution land-surface data. Two points from ~25–30 km reanalysis grids, 47 km apart, with different distances from the coast, cannot separate urban effects from coastal, topographic or model effects.

5. **The stagnation and scavenging features are empirical proxies.**
   - The stagnation threshold of 3.2 m/s was defined for daily mean winds, but we apply it hourly. Wind falls below it in about 82 % of hours, so the flag carries little information. The number of stagnant hours per day and the ventilation coefficient are more informative.
   - The rain scavenging coefficient (A = 8.4×10⁻⁵ s⁻¹, B = 0.79; NAME large-scale rain) ignores particle size, the difference between convective and stratiform rain, and in-cloud removal.
   - Boundary-layer height (and therefore the ventilation features) is missing from Jan–Jul 2024.

6. **Extremes are under-predicted.**
   - The models are trained to minimise average error, so they pull forecasts towards typical values. They detect almost no rare upper-tail events (POD ≤ 5 % at the P95 level), and persistence does better.
   - Tw never exceeded 27.9 °C, far below physiological danger limits (~31–35 °C). This study therefore covers *humid-heat variability*, not dangerous heatwaves.
   - A heatwave needs multi-day exceedance definitions, which we did not model.

7. **Hyperparameters were fixed and not tuned.**
   - This choice keeps the comparison fair and prevents any test-set leakage.
   - The XGBoost settings may not be optimal. A tuned XGBoost might beat the Random Forest, but tuning would need a separate inner validation split inside each training window.
   - M3 and M4 share their settings, so the comparison between them stays valid.

8. **The test period is short and specific.**
   - The test covers 2 years (Jan 2025 – Dec 2026) at 2 grid points, with no independent site.
   - The F4 wet-bulb result (ML worse than persistence) shows that performance depends on the regime. The July 2026 dry-air episodes were rarely seen in training.

9. **The timestamps are local model time.** Weather and AQ data are both in WIB (UTC+7) as Open-Meteo exported them. The two grid points used per site are 6–7 km apart, which is within one CAMS grid cell.

10. **Statistical tests.**
    - The bootstrap confidence intervals use 168-hour blocks to respect autocorrelation, but they do not correct for multiple comparisons.
    - The single significant M4 gain (Karawang PM2.5, +1.2 %) is small and should be described as preliminary.
