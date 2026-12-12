# Mathematical Formulation

Reference for the polyphemus-sim model: curve generation, the UVA/Padova physiology, and the behavioral layers that drive and modulate it.


## Per-Step Pipeline

```mermaid
flowchart TD
    EV["events<br/>meals · rescues · snacks · boluses · basal<br/>× injection-site quality"] --> IN["Padova inputs<br/>grams queued at 5 g/min · SC insulin · MDI basal as plasma insulin"]
    EV -.->|"guessed grams and GI, intended dose"| LOG["logged curves<br/>exported as total_carb / total_insulin; drive nothing"]
    IS["IS(t)<br/>diurnal × daily drift × illness × stress<br/>× glucotoxicity × postprandial IR"] --> MOD
    MOD["parameter modulation<br/>÷ IR on Vmx, kp3 · dawn, night, rebound, AR(1) flux on kp1<br/>alcohol on EGP · GI and AR(1) on gut and SC rates"] --> PAD
    IN --> PAD["UVA/Padova ODE<br/>RK4, 5 × 1 min"]
    PAD --> BG["BG = Gp / Vg<br/>clamped on export"]
    PAD --> CGM["CGM = Gsc / Vg × AR(1) noise<br/>BG_observed"]
    CGM --> BEH["patient behavior<br/>meals · boluses · hypo/hyper corrections · basal adjust"]
    BEH -.-> EV
```


## Patient Skill Profile

Sample from a 4D multivariate normal — `Sigma` has `SKILL_VARIANCE` on the diagonal and `SKILL_CORRELATION * SKILL_VARIANCE` off-diagonal — then squash and clamp:

    s_raw = (s1, s2, s3, s4) ~ N(0, Sigma)
    s_i   = sigmoid(s_raw_i) = 1 / (1 + exp(-s_raw_i))
    s_i   = clip(s_i, SKILL_MIN, SKILL_MAX)


## Carbohydrate Absorption Curves

Every carbohydrate curve is a gamma whose shape comes from a glycaemic index (`gi_gamma_params`, SPEC/invariants.md §5). Entry `n` of a curve is the amount appearing *during* step `n`, so `gamma_curve` integrates the gamma across the step — the mean of `GAMMA_CURVE_SUBSTEPS = 16` sub-step midpoints, starting from `t = 0`:

    C[n] = A * w[n] * mean{ t^(k - 1) * exp(-t / theta) : t in [n*dt, (n+1)*dt) }
           A s.t. sum_n C[n] = carb_grams

Averaging the density across the step is what sizes the leading edge: the first step of a `k = 2, theta = 15` rescue curve carries 37% of the peak and a `k = 3, theta = 30` bolus 1.5%, so a curve rises through its onset. `w[n]` is 1 except over the last `CURVE_TAIL_CLIP_FRACTION` (1/6) of the steps, where a smootherstep takes it to exactly 0, so no curve ends on a cliff. The same construction applies to every gamma curve — meals, rescue and follow-up carbs, and every bolus.

    g        = clip(GI, 0, 100) / 100
    k        = 4.5 + (2.0 - 4.5) * g
    theta    = 30.0 + (15.0 - 30.0) * g
    duration = clip(4 * k * theta, 120, 360)                    minutes

    meal_gi_mean = MEAL_GI_MEAN_MAX - MEAL_GI_DISCIPLINE_SPAN * s1       per patient
    meal GI      = clip(N(meal_gi_mean, MEAL_GI_SIGMA), 0, 100)          per meal

One curve per meal, summing to the meal's grams, `carb_amount`. Rescue and trend carbs use `RESCUE_CARB_GI` (100); the hypo follow-up snack uses `HYPO_FOLLOWUP_GI` (20).

### Logged carbohydrate

The patient logs a carb event at its true onset step (a pump patient's bolused meal at the bolus step), but the grams and the glycaemic index are guesses. A meal logs the same `carb_estimate` that sizes its bolus, so the log and the dose agree; every other carb event — rescue, follow-up snack, top-up, trend carbs — draws its own. Large meals are underestimated (Roversi 2020), and the guess is rounded to the patient's `carb_log_round_g`:

    bias(g)        = CARB_COUNT_UNDERBOLUS_BIAS - CARB_COUNT_LARGE_MEAL_SLOPE * max(0, g - CARB_COUNT_LARGE_MEAL_PIVOT_G) / g
    logged_grams   = round_to(carb_log_round_g, grams * max(0, 1 + N(bias(grams), carb_count_error_sigma)))
    gi_guess_sigma = GI_GUESS_SIGMA_BASE * (1.3 - s3)^2                  per patient
    logged_gi      = clip(GI + N(0, gi_guess_sigma), 0, 100)             per event

The logged curve is a second gamma, `gamma_curve(logged_grams, gi_gamma_params(logged_gi))`, laid at the true onset index and accumulated apart from the true one. A 0 g guess logs nothing — no curve and no event row. Nothing physiological reads the logged curve: Padova's gut, postprandial insulin resistance, carbs-on-board and the delayed-HGO rebound all read the true one. The guesses are drawn from a generator keyed on the simulator seed alone, so a seed's BG trace is independent of them.

The step dict exports the logged curve as `total_carb` and the true curve as `total_carb_true`; the `carb_g` and `carb_gi` point-event channels carry the guess.


## Insulin Action Curves

Both curves are glucose-lowering action; the parameter table is SPEC/invariants.md §5.

Bolus (rapid-acting): gamma curve whose duration and theta scale with dose about a 5U reference, per analogue class in `BOLUS_VARIANTS` (rapid: aspart, lispro; ultra-rapid: faster aspart, ultra-rapid lispro). Helper: `bolus_pk_for_dose(dose, k, theta, dia) -> (k, theta, duration_minutes)`. Meal boluses scale `k` and `theta` by `1 + N(0, 0.05)` each.

    sqrt_excess = sqrt(dose) - sqrt(5)
    duration_h  = clip(BOLUS_DIA_BASE_HOURS + BOLUS_DIA_DOSE_SCALE * sqrt_excess,
                       BOLUS_DIA_MIN_HOURS, BOLUS_DIA_MAX_HOURS)
    theta       = gamma_theta * (1 + BOLUS_THETA_DOSE_SLOPE * sqrt_excess)
    k           = gamma_k

Basal (long-acting): Bateman curve from `basal_curve()`, per analogue in `BASAL_VARIANTS` (glargine U100, glargine U300, degludec):

    f(t)   = exp(-ke · t) − exp(-ka · t)          t in hours, sampled at each step's start
    tmax   = ln(ka / ke) / (ka − ke)               5.3 h, 12 h, 12 h
    t_half = ln 2 / ke                             13.9 h, 18.4 h, 25 h

The action window (`action_hours`: 73, 101, 133 h) ends where 3% of the untruncated area remains, so daily doses overlap as at steady state. A smootherstep over the first `BASAL_ONSET_RAMP_HOURS` (3 h) eases each dose in from zero, so the summed basal has no corner at an injection, and one over the last `CURVE_TAIL_CLIP_FRACTION` (1/6) of the window tapers the residual to zero. Normalized so the area equals the dose.

An MDI patient starts at steady state: at step 0 the simulator queues the remaining tails of the once-daily doses taken before t = 0, at the habitual slot and the unadjusted `basal_dose`, and empties Padova's subcutaneous depot, since MDI basal enters as plasma insulin.

### Injection site quality (lipohypertrophy)

Every dose (basal, meal bolus, hyper correction, trend correction) is multiplied by a per-dose factor. Low `lifestyle_consistency` (s4) means poor site rotation and higher dose-to-dose variance; the PK shape (k, theta, duration) is set by the *intended* dose, only the absorbed amount varies:

    site_quality   ~ N(1.0, SITE_QUALITY_SIGMA_BASE * (1.5 - s4) ** 1.8)
    site_quality   = clip(site_quality, SITE_QUALITY_MIN, SITE_QUALITY_MAX)
    delivered_dose = intended_dose * site_quality

A basal dose contracts its factor toward 1.0 by `BASAL_SITE_QUALITY_DAMPING`, since long-acting depots absorb more consistently than rapid-acting ones.

### Logged insulin

The patient records the dose they injected, not the dose that reached the blood. Each insulin curve is accompanied by a logged curve scaled back to the intended amount, `delivered_curve * (intended_dose / delivered_dose)`, and by an event row carrying `intended_dose`. Only the delivered amount enters Padova. The step dict exports the log as `total_insulin`, `basal_insulin` and `bolus_insulin`, the delivered amounts as `total_insulin_true`, `basal_insulin_true` and `bolus_insulin_true`, and the `bolus_u` / `basal_u` point events carry the intended dose.


## Insulin Sensitivity

Diurnal pattern (`phase_shift` and `daily_drift` smooth-step-blend across midnight from yesterday to today over `IS_DRIFT_TRANSITION_HOURS`):

    morning = IS_MORNING_AMPLITUDE * exp(-0.5 * ((hour - IS_MORNING_PEAK_HOUR - phase_shift) / 2.0)^2)
    night   = -IS_NIGHT_DIP_AMPLITUDE * exp(-0.5 * ((night_hour - IS_NIGHT_DIP_HOUR) / 2.0)^2)
    diurnal = 1.0 + morning + night

    IS(t)   = diurnal * (1 + daily_drift) * illness_factor
              * stress_envelope
              * glucotox_factor * postprandial_ir
              * (1 + fast_noise)

`IS(t)` is a multiplier on the patient's own Padova insulin action: it divides `Vmx` and `kp3` (see Parameter modulation).

| Term | Sampling | Cadence |
| --- | --- | --- |
| `daily_drift` | `N(0, IS_DAILY_DRIFT_SIGMA * (1.5 - s4))` — consistent-lifestyle patients swing less day-to-day | once per day, blended across midnight |
| `phase_shift` | `N(0, IS_DAWN_PHASE_DAILY_SIGMA)` | once per day, blended across midnight |
| `fast_noise` | AR(1) at `NOISE_AR1_RHO_METABOLIC` about `N(0, IS_FAST_NOISE_SIGMA)`; that sigma is 0, so the term is identically 0 | every step |
| `illness_factor` | ramps toward `illness_is_target` at `ILLNESS_IS_RAMP_RATE` per day; rests at 1.0 when healthy | always applied |
| `stress_envelope` | trapezoidal `envelope_intensity()` blending the raw factor against 1.0 | per event |

### Glucotoxicity

A slow EMA of true BG (3h half-life) drives transient insulin resistance when chronically elevated, closing a positive feedback loop (high BG → more IR → harder to bring down):

    glucotox_bg_ema += α * (BG - glucotox_bg_ema)   where α = 1 - 0.5^(dt / half_life)
    if glucotox_bg_ema > GLUCOTOX_BG_THRESHOLD:
        intensity = min(1, (ema - threshold) / (max_bg - threshold))
        glucotox_factor = 1 + GLUCOTOX_MAX_IS_INCREASE * intensity
    else:
        glucotox_factor = 1.0

### Postprandial insulin resistance

In T1DM the incretin / GLP-1 axis is blunted and there is no endogenous insulin response, so the meal-time sensitivity boost non-diabetics get is absent; the absorbing-carb state is if anything mildly insulin-*resistant*. IR is therefore raised while carbs absorb, saturating in active carb load:

    penalty = POSTPRANDIAL_IR_PENALTY_FACTOR * active_carb / (POSTPRANDIAL_IR_PENALTY_HALF + active_carb)
    postprandial_ir = 1 + penalty


## UVA/Padova Physiology

BG is the UVA/Padova model (Dalla Man 2007; the 2008 version simglucose implements), in `padova.py`. Thirteen states: stomach `Qsto1`, `Qsto2` and gut `Qgut` (mg); plasma and tissue glucose `Gp`, `Gt` (mg/kg); plasma insulin `Ip`, insulin action `X`, delayed insulin `I1`, `Id`, liver insulin `Il`, subcutaneous insulin `Isc1`, `Isc2` (pmol/kg); interstitial glucose `Gsc` (mg/kg):

    dQsto1 = D - kmax Qsto1
    dQsto2 = kmax Qsto1 - kgut Qsto2
    dQgut  = kgut Qsto2 - kabs Qgut
    Ra     = f kabs Qgut / BW
    EGP    = max(0, kp1 - kp2 Gp - kp3 Id)
    E      = ke1 max(0, Gp - ke2)
    dGp    = EGP + Ra - Fsnc - E - k1 Gp + k2 Gt
    dGt    = -(Vm0 + Vmx X) Gt / (Km0 + Gt) + k1 Gp - k2 Gt
    dIp    = -(m2 + m4) Ip + m1 Il + ka1 Isc1 + ka2 Isc2 + Ip_in
    dX     = -p2u X + p2u (Ip / Vi - Ib)
    dI1    = -ki (I1 - Ip / Vi)
    dId    = -ki (Id - I1)
    dIl    = -(m1 + m30) Il + m2 Ip
    dIsc1  = u_sc - (ka1 + kd) Isc1
    dIsc2  = kd Isc1 - ka2 Isc2
    dGsc   = ksc (Gp - Gsc)

    kgut = kmin + (kmax - kmin) / 2 * (tanh(a (Qsto - b Dbar)) - tanh(c (Qsto - d Dbar)) + 2)
    a = 5 / (2 Dbar (1 - b)),   c = 5 / (2 Dbar d),   Qsto = Qsto1 + Qsto2

`Dbar` is the stomach content when the current eating bout began plus the grams eaten since (mg); `kgut = kmax` while `Dbar = 0`. Grams join a queue swallowed at 5 g/min (`D`, mg/min). A state's derivative is zero once it reaches zero, as in simglucose. RK4 at 1 minute with inputs held over the minute, five minutes per simulator step; a bolus enters in the first minute. `scripts/validate_padova.py` checks the port against simglucose on its 30 patients.

True BG is `Gp / Vg` and the CGM reads `Gsc / Vg`. Exported BG is clamped to `[BG_CLAMP_MIN, BG_CLAMP_MAX]` = [1, 400] mg/dL; the state is only kept non-negative (`run_minutes` clamps the mass states at zero after each RK4 step). 1 mg/dL is far below the 40 mg/dL CGM reporting floor and exists to keep the Kovatchev log transform defined. The model has no glucagon counter-regulation.

### Inputs

Insulin in U/min enters as `x 6000 / BW` pmol/kg/min.

| Input | Source |
| --- | --- |
| `D` | grams of each carb event at its onset step, queued |
| `u_sc` | bolus units in the step's first minute; pump basal `amount / DT_MINUTES` per minute |
| `Ip_in` | MDI long-acting basal: the Bateman curve's per-step amount `/ DT_MINUTES`, times the post-hypo stand-down factor |

### Parameter modulation

Each step the base parameters are rescaled:

    Vmx       = Vmx0 / IR(t)
    kp1       = a_alc (kp1_0 + (dawn - night_dip + meal_rebound + ar_flux) * 1000 / (60 BW))
    kp2       = a_alc kp2_0
    kp3       = a_alc kp3_0 / IR(t)
    kmax, kmin, kabs = base * g_gi * (1 + ar_carb)
    ka1, ka2  = base * (1 + ar_insulin)

`IR(t)` is the insulin-resistance factor above; `dawn`, `night_dip`, `meal_rebound` and `ar_flux` (Glucose-flux noise, below) are in g/h; `a_alc` is the alcohol envelope's factor. The GI factor is `g = clip(peak(PADOVA_GI_REF) / peak(gi), PADOVA_GI_FACTOR_CLIP)` with `peak` the mode of the §5 carb gamma; when grams `m` at factor `g_m` arrive with `Q` grams still in the gut, `g_gi <- (Q g_gi + m g_m) / (Q + m)`.

### Patients

`padova.derive` builds the basal steady state from 26 free parameters (Dalla Man 2007), with `HEb = 0.6`, `f = 0.9`, `ke1 = 0.0005`, `ke2 = 339`, `Fsnc = 1`:

    Gpb  = Gb Vg
    Gtb  = (Fsnc - EGPb + k1 Gpb) / k2
    Vm0  = (EGPb - Fsnc) (Km0 + Gtb) / Gtb
    m30  = HEb m1 / (1 - HEb)
    Isc1 = u2ss / (kd + ka1),   Isc2 = kd Isc1 / ka2
    Ipb  = (ka1 Isc1 + ka2 Isc2) / (m2 + m4 - m1 m2 / (m1 + m30))
    Ib   = Ipb / Vi,   Ilb = m2 Ipb / (m1 + m30)
    kp1  = EGPb + kp2 Gpb + kp3 Ib

`padova.sample_patient` draws `z ~ N(mu, (1 - lambda) S + lambda diag(S))`, `lambda = 0.5`, over the log of 24 free parameters and the logit of `b` and `d`; `mu` and `S` are the moments of simglucose's 10 adults (`padova_adults.json`), and a draw outside `[min / 1.25, 1.25 max]` of those adults is redrawn. An accepted draw then takes `Vmx <- s Vmx`, `kp3 <- s kp3`, `u2ss <- u2ss / s` with `s = INSULIN_POTENCY_SCALE` (1.8): `kp3 Ib` and the steady state are unchanged, and each unit of insulin acts `s` times as strongly. `generate_patient` then scales `kd`, `ka1`, `ka2` by `a = t_peak(aspart) / t_peak(bolus_type)` (gamma mode `(k - 1) theta`; 1.11 for the ultra-rapid analogues), re-derives the state, and rescales ICR and CF by the ratio of their new ideals to the old.

`padova.therapy` derives the ideal settings: basal `u2ss BW / 6000 * 1440` U/day; ICR `= 50 / B` with `B` the bolus that brings BG back to `Gb` 5 h after 50 g; CF `= Gb - BG` 6 h after 1 U. The patient's own settings:

    icr        = ICR_ideal * exp(N(0, ICR_MISTUNE_LOG_SIGMA))
    cf         = CF_ideal  * exp(N(0, CF_MISTUNE_LOG_SIGMA))
    basal_dose = clip(basal_ideal * (1 + N(0, BASAL_DOSE_REL_SIGMA (1.5 - s3)^2.5)),
                      BASAL_DOSE_MIN_FRAC basal_ideal, BASAL_DOSE_MAX_FRAC basal_ideal)


## CGM Observation Model

The sensor reports Padova's interstitial glucose `IG = Gsc / Vg`, which trails plasma with the patient's own time constant `1 / ksc` (7–20 min), times time-correlated multiplicative noise — never the instantaneous true BG:

    ar_cgm      = NOISE_AR1_RHO_SENSOR * ar_cgm + NOISE_AR1_INNOV_SENSOR * N(0, CGM_NOISE_FRACTION)
    BG_observed = clip(IG * (1 + ar_cgm), BG_CLAMP_MIN, BG_CLAMP_MAX)

Multiplying the reading makes the noise std scale with BG, matching real CGM MARD characteristics. `NOISE_AR1_RHO_SENSOR = 0.92` (~42 min half-life, with `NOISE_AR1_INNOV_SENSOR = sqrt(1 - 0.92^2)`) gives smoothly-drifting offsets over 30-60 min windows rather than white-noise spikes. Every consumer of `BG_observed` — corrections, hypo detection, the exported CGM channel — sees this value, not the current step's true BG.


## Circadian and Delayed Glucose Production

The cortisol dawn surge and the deep-sleep trough are Gaussians in g/h, per-patient amplitudes, added to `kp1` (see Parameter modulation):

    dawn      = dawn_hgo_amplitude * exp(-0.5 ((hour - DAWN_HGO_PEAK_HOUR) / DAWN_HGO_SIGMA_HOURS)^2)
    night_dip = night_hgo_dip_amplitude * exp(-0.5 ((night_hour - NIGHT_HGO_DIP_HOUR) / NIGHT_HGO_DIP_SIGMA_HOURS)^2)

`meal_rebound` is the sum over active `meal_hgo_effects` of `magnitude * envelope_intensity`.

### Delayed-meal rebound

Each meal above `DELAYED_HGO_MEAL_THRESHOLD_GRAMS` schedules extra glucose production 3.5-5.5h later lasting 2.7-7.0h, shaped by the trapezoidal `envelope_intensity()` with `DELAYED_HGO_RAMP_HOURS` ramps. Models the delayed gluconeogenesis from amino acids and cortisol response that drive nocturnal hyperglycemia after a large dinner:

    excess     = carb_amount - DELAYED_HGO_MEAL_THRESHOLD_GRAMS
    magnitude  = min(DELAYED_HGO_MAX_BUMP, DELAYED_HGO_PER_GRAM * excess)   (g/hr)
    delay      ~ U(DELAYED_HGO_DELAY_HOURS_MIN, DELAYED_HGO_DELAY_HOURS_MAX)
    duration   ~ U(DELAYED_HGO_DURATION_HOURS_MIN, DELAYED_HGO_DURATION_HOURS_MAX)

## Correction Behavior

Hypo correction (BG_observed < hypo_threshold):

    skill_avg         = (attentiveness + dosing_competence) / 2
    dev               = skill_avg - HYPO_THRESHOLD_SKILL_MID
    gain              = HYPO_THRESHOLD_SKILL_SPAN / (HYPO_THRESHOLD_SKILL_MID - SKILL_MIN)   if dev < 0
                        HYPO_THRESHOLD_SKILL_SPAN / (SKILL_MAX - HYPO_THRESHOLD_SKILL_MID)   otherwise
    hypo_threshold    = HYPO_THRESHOLD_MEDIAN + gain * dev

    rescue_cob        = sum of the not-yet-absorbed correction-carb curve from t onward (g)
    awareness         = COB_AWARENESS_BASE + COB_AWARENESS_SKILL * dosing_competence
    iob               = sum of the not-yet-acted bolus curve from t onward (U)
    cob_consideration = awareness * (rescue_cob * RESCUE_BELIEVED_RISE_PER_G
                                     - HYPO_RESCUE_IOB_WEIGHT * iob * correction_factor)
    projected_bg      = BG_observed + cob_consideration
    deficit           = hypo_threshold + HYPO_RESCUE_TARGET_MARGIN - projected_bg
    correction_grams  = max(HYPO_RESCUE_MIN_GRAMS, deficit / RESCUE_BELIEVED_RISE_PER_G
                            * (HYPO_RESCUE_DEFICIT_GAIN + panic_factor * HYPO_RESCUE_PANIC_GAIN))

The trigger is the per-patient `hypo_threshold`, sampled once in `generate_patient` from that patient's own `skill_avg`: attentive/competent patients act on the drop earlier. The gain is piecewise about `HYPO_THRESHOLD_SKILL_MID = 0.5` because `SKILL_MIN` and `SKILL_MAX` (0.15 / 0.98) are not symmetric around it, so the population spans `HYPO_THRESHOLD_MEDIAN ± HYPO_THRESHOLD_SKILL_SPAN` — 58.5 to 78.5 mg/dL, median 68.5 — with median skill landing on the median threshold. The same value defines "low" everywhere else the patient acts on it. A meal bolus is gated on the patient glancing at the CGM first — probability `BOLUS_BG_CHECK_BASE_PROB + 0.05 * attentiveness`, so 0.95 to 0.999 and not a certainty — and on that glance the bolus is skipped below the threshold and scaled by `BOLUS_REDUCE_FACTOR_BASE + 0.3 * dosing_competence` within `BOLUS_REDUCE_MARGIN` (30 mg/dL) above it.

The deficit is measured against `projected_bg`, not the current reading: this is the recheck half of the rule of 15, so rescue glucose already swallowed and still absorbing is counted before more is eaten, and half the drop the bolus insulin still acting will cause is subtracted. One rescue covers the whole projected deficit, so a deep low is not treated in small, frequent doses. Only correction carbs are counted (tracked separately from meal carbs, which arrive with a bolus attached), `RESCUE_BELIEVED_RISE_PER_G` converts grams to the mg/dL the patient believes they will raise, and `awareness` = `COB_AWARENESS_BASE + COB_AWARENESS_SKILL * dosing_competence` rises to 0.89 at the `SKILL_MAX` ceiling of 0.98, approaching but never reaching its 0.90 limit. When `projected_bg >= hypo_threshold` the patient waits instead of eating. With probability `RAGE_EAT_PROBABILITY_BASE * (1 - dosing_competence)` the arithmetic is discarded (`cob_consideration = 0`) and the patient treats on the raw reading.

CGM alerts (`LOW_ALERT`, `URGENT_LOW_ALARM`) and severe hypo (BG_observed < `SEVERE_HYPO_THRESHOLD`) bypass the CGM check interval, but a `SEVERE_HYPO_REFRACTORY_MIN` gate still applies between back-to-back doses so stacked carbs don't sawtooth into post-correction hypers. After any hypo correction on MDI or a sensor-augmented pump, basal is scaled down along a sin² envelope, to `POST_HYPO_BASAL_SUSPEND_FACTOR` at its deepest, over `POST_HYPO_BASAL_SUSPEND_DURATION_HOURS` (pump-suspend / temp-basal analogue); overlapping envelopes combine as `1 − Π(1 − envelope)`, and skill-gated patients (`skill_avg > HYPO_FOLLOWUP_SKILL_THRESHOLD`) eat a slow-carb follow-up snack of `HYPO_FOLLOWUP_FRACTION × correction_grams`.

Hyper correction (BG_observed > eff_high_thresh):

    eff_high_thresh   = BG_HIGH_THRESHOLD - 25 * skill_avg
    iob_awareness     = 1 on a pump, else 0.7 + 0.3 * dosing_competence
    iob_consideration = IOB * correction_factor * iob_awareness
    adjusted_excess   = max(0, (BG_observed - BG_TARGET) - iob_consideration)
    correction_dose   = max(0.5, adjusted_excess / correction_factor * (1 + noise))
    urgency           = min(3, 1 + max(0, (BG_observed - BG_HIGH_THRESHOLD) / 50))
    patience          = patience_time / urgency

Subtracting the insulin-on-board term before sizing stops patients from stacking corrections. Urgency saturates at 3 (reached at BG = 300), shortening the patience window for sustained highs.

Above `RAGE_BOLUS_BG_THRESHOLD` rage bolusing may occur, with probability proportional to `(1.2 - dosing_competence)`.


## Basal Adjustment

Daily adjustment based on a 3-day rolling mean BG (`recent_mean`):

    if recent_mean > 150:
        overshoot     = min((recent_mean - 150) / 80, 1)
        skill_factor  = 0.4 + 0.6 * competence
        trigger_mean  = max(recent_mean, one_day_mean)
        extreme_boost = 1 + 0.5 * min(1, (trigger_mean - 200) / 50)   if trigger_mean > 200, else 1
        adjustment    = 1 + overshoot * (BASAL_CORRECTION_MAX_ADJUSTMENT * skill_factor) * extreme_boost

    elif recent_mean < 115:
        undershoot = min((115 - recent_mean) / 50, 1)
        adjustment = 1 - undershoot * BASAL_CORRECTION_MAX_ADJUSTMENT * competence

The asymmetric thresholds (150 / 115) intentionally bias toward correcting persistent hyperglycemia faster than persistent mild hypoglycemia. On the high path skill scales only partially and `extreme_boost` accelerates recovery when the 3-day or single-day mean runs above 200; the low path keeps full skill scaling.


## Behavioral & Stochastic Features

Mechanisms that perturb the deterministic core above, closing the gap between an idealized model and a free-living patient.

### Per-step absorption noise

AR(1) multiplicative terms on Padova's gut rates and subcutaneous absorption rates (see Parameter modulation). The carb sigma is 0, so its term is identically 0; the insulin sigma is fitted:

    ar_carb    ~ AR(1) of N(0, CARB_ABSORPTION_NOISE_SIGMA)      scales kmax, kmin, kabs
    ar_insulin ~ AR(1) of N(0, INSULIN_ABSORPTION_NOISE_SIGMA)   scales ka1, ka2

Absorption noise is physiology, not a property of the record: the logged curves never see it.

### Glucose-flux noise

An additive AR(1) term in g/h on `kp1`, independent of insulin, standing for glucose appearance and disposal the model does not carry (counter-regulation, activity, unlogged intake):

    sigma_p  = FLUX_NOISE_SIGMA_G_PER_HR * exp(N(0, FLUX_NOISE_LOG_SIGMA))      per patient
    ar_flux  = FLUX_NOISE_RHO * ar_flux + sqrt(1 - FLUX_NOISE_RHO^2) * N(0, sigma_p)   per step

`EGP = max(0, ...)` clips the negative side once insulin has suppressed production, so the term raises mean BG slightly. The constants are calibrated to the per-subject distribution, over MetaboNet's open-loop pump (SAP) subjects, of four CGM statistics: the share of 30-min-ahead change explained by a linear predictor on the past hour, its 10–90% residual width, the lag-6 autocorrelation of 5-min deltas, and the SDs of the first and second differences. Simulated SAP patients are scored against them.

`ar_flux` and the CGM's `ar_cgm` draw from their own stream, `default_rng([NOISE_SEED_STREAM, seed])`, one value each per step. The patient, the plan and every behavioural draw on `self.rng` are therefore independent of both, and deep copies of a simulator — the cache's tail arms — continue the same noise whatever dose each receives.

### Stress IS envelope

Stress events transiently raise IS (more resistant), with per-day probability `STRESS_PROBABILITY_BASE - STRESS_LIFESTYLE_WEIGHT * s4`:

    is_factor          ~ U(STRESS_IS_FACTOR_MIN, STRESS_IS_FACTOR_MAX)
    duration           ~ U(STRESS_DURATION_HOURS_MIN, STRESS_DURATION_HOURS_MAX)
    stress_envelope(t) = 1 + (is_factor - 1) * envelope_intensity(t; start, end, STRESS_IS_RAMP_HOURS)

### Alcohol suppression envelope

Drinking suppresses endogenous glucose production multiplicatively (`a_alc` on `kp1`, `kp2`, `kp3`), with an onset delay, plateau, and ramp-down, and accounts for the nocturnal-hypo pattern after evening drinking:

    hgo_reduction ~ U(ALCOHOL_HGO_REDUCTION_MIN, ALCOHOL_HGO_REDUCTION_MAX)
    duration      ~ U(ALCOHOL_DURATION_HOURS_MIN, ALCOHOL_DURATION_HOURS_MAX)
    onset_delay   ~ U(ALCOHOL_ONSET_DELAY_HOURS_MIN, ALCOHOL_ONSET_DELAY_HOURS_MAX)
    alcohol_factor(t) = 1 - hgo_reduction * envelope_intensity(t; start+onset, start+onset+duration,
                                                                ALCOHOL_HGO_RAMP_HOURS)

### Trend-based anticipatory corrections

Attentive patients with sufficient skill act on a recent BG trend before crossing a threshold. From a sliding window of the last `TREND_CORRECTION_WINDOW_STEPS` BG samples, a preemptive correction bolus is considered when `trend > TREND_HIGH_RATE_THRESHOLD` and BG is approaching the upper band; a preemptive snack when `trend < TREND_LOW_RATE_THRESHOLD` and BG is approaching the lower band. The projected rise/fall over the next `2 * TREND_CORRECTION_WINDOW_STEPS` steps sizes the dose / carbs.

    trend = (window[-1] - window[0]) / (TREND_CORRECTION_WINDOW_STEPS - 1)   (mg/dL/step)

### Anomalous absorption events

With per-day probability `ANOMALOUS_EVENT_PROBABILITY`, that day's first meal absorbs anomalously slowly — delayed gastric emptying or an unusual food:

    GI ~ U(0, ANOMALOUS_MEAL_GI_MAX)

### Rare event days

With per-day probability `RARE_EVENT_PROBABILITY`, three of the four skills — dietary discipline (s1), dosing competence (s3), lifestyle consistency (s4) — are degraded for that day; attentiveness (s2) is unchanged. Models the chaotic days (illness onset, travel, emotional events) even well-controlled patients have:

    skill_penalty ~ RARE_EVENT_SKILL_REDUCTION + U(0, 0.3)
    s_i(today)    = max(s_i - skill_penalty, 0.05)   for i in {1, 3, 4}


## Counterfactual tails

`cache_simulator.py` cuts every cached row at a boundary and continues it once per arm. The contract — geometry, arm order, dose distributions, array names — is `../polyphemus-common/SPEC/cache.md`. What follows is the mechanism inside the simulator.

Setting `T1DMSimulator.behaviour_enabled = False` suppresses exactly three things in `generate()`: planning the day's events, activating pending ones, and `_check_and_correct`. Everything else runs unchanged — `_plan_day`, every curve and Padova input already injected, the pump's programmed basal, the Padova state and its parameter modulation, and the CGM noise. The day still rolls over, so `_today_wake_idx` and `_today_sleep_idx` shift by `STEPS_PER_DAY` instead of being re-drawn.

Each arm is a `copy.deepcopy` of the simulator taken at the boundary, so all four start from one RNG state. No physiologic draw is conditioned on blood glucose, so the arms stay in lockstep and differ only by the curve injected at tail step 0:

    delivered_bolus = gamma_curve(intended_units * site_factor, bolus_pk_for_dose(intended_units))
    logged_bolus    = delivered_bolus / site_factor
    true_carb       = gamma_curve(grams, gi_gamma_params(GI))
    logged_carb     = gamma_curve(guessed_grams, gi_gamma_params(guessed_GI))

`inject_bolus` and `inject_carbs` consume no randomness. The site factor comes from `_site_quality` and the carb guess from `_logged_carb`, both taken once on a throwaway deep copy of the boundary simulator: the two bolus arms share one factor and the two carbohydrate arms share one guess, and the boundary simulator's own `rng` and `_log_rng` are left where the context ended, so arm 0 continues it exactly.


## Unit Conventions

All curve values are in "amount per step" units:

| Channel | Unit | Normalization |
| --- | --- | --- |
| Carb curves (true, and logged) | grams per step | sum of curve = total grams |
| Insulin curves | units per step | sum of curve = total units |
| `hgo`, `glucose_in`, `glucose_out` | grams per step | Padova EGP, EGP + Ra and uptake in mg/kg/min, times `BW * DT_MINUTES / 1000` |

Both `gamma_curve` and `basal_curve` normalize so that `sum(values) = total_amount`; `gamma_curve` reaches that per-step meaning by integrating the gamma across each step (see Carbohydrate Absorption Curves). There is no `flat_curve` — `basal_curve` (Bateman PK, smooth onset/peak/decline) replaced it. Never pass a rate where `total_amount` is expected.
