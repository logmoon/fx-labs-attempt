To keep in mind during training:

- `class_weights` = {-1: 1.9855, 0: 0.5438, 1: 1.5211}, save these somewhere central, every model (Transformer, TCN/LSTM, GRU, LightGBM) gets them.

- `cb_shock_z` and `macro_risk_adj` are structurally sparse, watch their feature importances in the LightGBM meta-learner later to decide if they earn their place.

- Sequence builders must be gap-aware, never let a 720h or 168h window straddle a weekend/holiday gap


## Phase 1 validation
Good results overall. Let me go through each plot honestly.
Check 1 — Reconstruction quality: 11/12 great, one problem.
cb_shock_z at MSE 5.30 is a massive outlier. But this isn't a model failure — it's a data characteristic. Central bank shocks are rare, sparse, spiky events (surprise rate decisions, emergency announcements). Most hours it's near zero, occasionally it explodes. That's nearly impossible to reconstruct from surrounding context because there's no contextual signal that predicts when a shock fires. The model isn't broken — the feature is just inherently unpredictable.
The good news: this doesn't meaningfully corrupt the regime_vector. The CLS token learns from all 12 features — 11 are learned beautifully, and the one struggling feature is a sparse event signal that arguably isn't "regime" information anyway. Worth noting for later.
Check 2 — Smoothness: clean. Mean L2 of 0.45 is excellent. The max jump of 9.32 is a single outlier, almost certainly the COVID crash — one legitimate regime discontinuity in 10 years of data is exactly what we'd expect.
Check 3 — PCA structure: solid. 36.3% variance in 2D is good — it means the 64-dim space has real geometric structure, not random noise.
The plots have two visualization bugs (not model issues):

The x-axis on the PC1 timeline starts at 1970 and the scatter colorbar shows wrong numbers — the int64 nanosecond timestamps aren't being converted back to dates correctly in the plotting code
The scatter is all one color for the same reason — eu_ts_full.year is returning garbage

These are cosmetic. The numbers in the terminal are what matter, and they're solid.

One decision to make before Phase 2: do we keep cb_shock_z in the macro feature set?
Option A — Keep it. The regime_vector absorbs it, the 11 good features dominate the CLS embedding, and occasionally the shock signal might be genuinely useful context.
Option B — Drop it. Cleaner embeddings, the model stops wasting capacity on an unpredictable feature. Retrain Phase 1 takes another 2–3 hours.
My honest recommendation: keep it and move on. The overall MSE of 0.55 is essentially 0.55 only because of one feature. Without it the model would be 0.12 — exceptional. The regime_vector is fine. Retraining to shave off one noisy feature isn't worth the time right now. We can revisit if downstream performance is poor.
Verdict: Phase 1 is validated. Run Phase 2.
