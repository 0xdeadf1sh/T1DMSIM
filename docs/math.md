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

Every carbohydrate curve is a gamma shaped by a glycaemic index (`gi_gamma_params`, SPEC/invariants.md §5). Entry `n` is the amount appearing *during* step `n`, so `gamma_curve` integrates across the step: the mean of `GAMMA_CURVE_SUBSTEPS = 16` sub-step midpoints, from `t = 0`:

    C[n] = A * w[n] * mean{ t^(k - 1) * exp(-t / theta) : t in [n*dt, (n+1)*dt) }
           A s.t. sum_n C[n] = carb_grams

Step averaging sizes the leading edge: the first step of a `k = 2, theta = 15` rescue curve carries 37% of the peak, a `k = 3, theta = 30` bolus 1.5%. `w[n]` is 1 except over the last `CURVE_TAIL_CLIP_FRACTION` (1/6) of the steps, where a smootherstep takes it to exactly 0, so no curve ends on a cliff. Every gamma curve — meals, rescue and follow-up carbs, every bolus — is built this way.

    g        = clip(GI, 0, 100) / 100
    k        = 4.5 + (2.0 - 4.5) * g
    theta    = 30.0 + (15.0 - 30.0) * g
    duration = clip(4 * k * theta, 120, 360)                    minutes

    meal_gi_mean = MEAL_GI_MEAN_MAX - MEAL_GI_DISCIPLINE_SPAN * s1       per patient
    meal GI      = clip(N(meal_gi_mean, MEAL_GI_SIGMA), 0, 100)          per meal

One curve per meal, summing to `carb_amount` grams. Rescue and trend carbs use `RESCUE_CARB_GI` (100); the hypo follow-up snack `HYPO_FOLLOWUP_GI` (20).

### Logged carbohydrate

A carb event is logged at its true onset step (a pump patient's bolused meal at the bolus step), with guessed grams and GI. A meal logs the `carb_estimate` that sizes its bolus; every other carb event (rescue, follow-up snack, top-up, trend carbs) draws its own. Large meals are underestimated (Roversi 2020); the guess is rounded to the patient's `carb_log_round_g`:

    bias(g)        = CARB_COUNT_UNDERBOLUS_BIAS - CARB_COUNT_LARGE_MEAL_SLOPE * max(0, g - CARB_COUNT_LARGE_MEAL_PIVOT_G) / g
    logged_grams   = round_to(carb_log_round_g, grams * max(0, 1 + N(bias(grams), carb_count_error_sigma)))
    gi_guess_sigma = GI_GUESS_SIGMA_BASE * (1.3 - s3)^2                  per patient
    logged_gi      = clip(GI + N(0, gi_guess_sigma), 0, 100)             per event

The logged curve, `gamma_curve(logged_grams, gi_gamma_params(logged_gi))`, starts at the true onset index and accumulates separately. A 0 g guess logs no curve and no event row. Nothing physiological reads it: Padova's gut, postprandial IR, carbs-on-board and the delayed-HGO rebound read the true curve. Guesses come from a generator keyed on the simulator seed alone, so a seed's BG trace does not depend on them.

Exports: `total_carb` (logged), `total_carb_true` (true); the `carb_g` and `carb_gi` point events carry the guess.


## Insulin Action Curves

Both curves are glucose-lowering action; the parameter table is SPEC/invariants.md §5.

Bolus (rapid-acting): gamma curve; duration and theta scale with dose about 5 U, per analogue class in `BOLUS_VARIANTS` (rapid: aspart, lispro; ultra-rapid: faster aspart, ultra-rapid lispro). `bolus_pk_for_dose(dose, k, theta, dia) -> (k, theta, duration_minutes)`. Meal boluses scale `k` and `theta` by `1 + N(0, 0.05)` each.

    sqrt_excess = sqrt(dose) - sqrt(5)
    duration_h  = clip(BOLUS_DIA_BASE_HOURS + BOLUS_DIA_DOSE_SCALE * sqrt_excess,
                       BOLUS_DIA_MIN_HOURS, BOLUS_DIA_MAX_HOURS)
    theta       = gamma_theta * (1 + BOLUS_THETA_DOSE_SLOPE * sqrt_excess)
    k           = gamma_k

Basal (long-acting): Bateman curve from `basal_curve()`, per analogue in `BASAL_VARIANTS` (glargine U100, glargine U300, degludec):

    f(t)   = exp(-ke · t) − exp(-ka · t)          t in hours, sampled at each step's start
    tmax   = ln(ka / ke) / (ka − ke)               5.3 h, 12 h, 12 h
    t_half = ln 2 / ke                             13.9 h, 18.4 h, 25 h

The action window (`action_hours`: 73, 101, 133 h) ends where 3% of the untruncated area remains, so daily doses overlap as at steady state. A smootherstep over the first `BASAL_ONSET_RAMP_HOURS` (3 h) eases each dose in, so the summed basal has no corner at an injection; one over the last `CURVE_TAIL_CLIP_FRACTION` (1/6) tapers the residual to zero. Area equals the dose.

An MDI patient starts at steady state: at step 0 the simulator queues the remaining tails of the once-daily doses before t = 0 (habitual slot, unadjusted `basal_dose`) and empties Padova's subcutaneous depot, since MDI basal enters as plasma insulin.

### Injection site quality (lipohypertrophy)

Every dose (basal, meal bolus, hyper correction, trend correction) is multiplied by a per-dose factor. Low `lifestyle_consistency` (s4) means poor site rotation and more variance. The *intended* dose sets the PK shape (k, theta, duration); only the absorbed amount varies:

    site_quality   ~ N(1.0, SITE_QUALITY_SIGMA_BASE * (1.5 - s4) ** 1.8)
    site_quality   = clip(site_quality, SITE_QUALITY_MIN, SITE_QUALITY_MAX)
    delivered_dose = intended_dose * site_quality

A basal dose contracts its factor toward 1.0 by `BASAL_SITE_QUALITY_DAMPING`: long-acting depots absorb more consistently.

### Logged insulin

The patient logs the injected dose, not the absorbed one. Each insulin curve has a logged curve, `delivered_curve * (intended_dose / delivered_dose)`, and an event row carrying `intended_dose`. Only the delivered amount enters Padova.

| Export | Carries |
| --- | --- |
| `total_insulin`, `basal_insulin`, `bolus_insulin` | logged |
| `total_insulin_true`, `basal_insulin_true`, `bolus_insulin_true` | delivered |
| `bolus_u`, `basal_u` point events | intended dose |


## Insulin Sensitivity

Diurnal pattern (`phase_shift` and `daily_drift` smooth-step-blend across midnight from yesterday to today over `IS_DRIFT_TRANSITION_HOURS`):

    morning = IS_MORNING_AMPLITUDE * exp(-0.5 * ((hour - IS_MORNING_PEAK_HOUR - phase_shift) / 2.0)^2)
    night   = -IS_NIGHT_DIP_AMPLITUDE * exp(-0.5 * ((night_hour - IS_NIGHT_DIP_HOUR) / 2.0)^2)
    diurnal = 1.0 + morning + night

    IS(t)   = diurnal * (1 + daily_drift) * illness_factor
              * stress_envelope
              * glucotox_factor * postprandial_ir
              * (1 + fast_noise)

`IS(t)` divides the patient's Padova `Vmx` and `kp3` (see Parameter modulation).

| Term | Sampling | Cadence |
| --- | --- | --- |
| `daily_drift` | `N(0, IS_DAILY_DRIFT_SIGMA * (1.5 - s4))` | once per day, blended across midnight |
| `phase_shift` | `N(0, IS_DAWN_PHASE_DAILY_SIGMA)` | once per day, blended across midnight |
| `fast_noise` | AR(1) at `NOISE_AR1_RHO_METABOLIC` about `N(0, IS_FAST_NOISE_SIGMA)`; that sigma is 0, so the term is identically 0 | every step |
| `illness_factor` | ramps toward `illness_is_target` at `ILLNESS_IS_RAMP_RATE` per day; rests at 1.0 when healthy | always applied |
| `stress_envelope` | trapezoidal `envelope_intensity()` blending the raw factor against 1.0 | per event |

### Glucotoxicity

A slow EMA of true BG (3 h half-life) raises insulin resistance when chronically elevated, a positive feedback loop (high BG → more IR → harder to lower):

    glucotox_bg_ema += α * (BG - glucotox_bg_ema)   where α = 1 - 0.5^(dt / half_life)
    if glucotox_bg_ema > GLUCOTOX_BG_THRESHOLD:
        intensity = min(1, (ema - threshold) / (max_bg - threshold))
        glucotox_factor = 1 + GLUCOTOX_MAX_IS_INCREASE * intensity
    else:
        glucotox_factor = 1.0

### Postprandial insulin resistance

In T1DM the incretin / GLP-1 axis is blunted and there is no endogenous insulin, so there is no meal-time sensitivity boost; the absorbing state is mildly insulin-*resistant*. IR rises while carbs absorb, saturating in active carb load:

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

`Dbar` (mg) is the stomach content when the current eating bout began plus the grams eaten since; `kgut = kmax` while `Dbar = 0`. Grams join a queue swallowed at 5 g/min (`D`, mg/min). A state's derivative is zero once the state reaches zero, as in simglucose. RK4 at 1 minute, inputs held over the minute, five minutes per simulator step; a bolus enters in the first minute. `scripts/validate_padova.py` checks the port against simglucose on its 30 patients.

True BG is `Gp / Vg`; the CGM reads `Gsc / Vg`. Exported BG is clamped to `[BG_CLAMP_MIN, BG_CLAMP_MAX]` = [1, 400] mg/dL; the state is only kept non-negative (`run_minutes` clamps mass states at zero after each RK4 step). The 1 mg/dL floor, far below the 40 mg/dL CGM reporting floor, keeps the Kovatchev log transform defined. No glucagon counter-regulation.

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

`IR(t)` is the insulin-resistance factor above; `dawn`, `night_dip`, `meal_rebound` and `ar_flux` (Glucose-flux noise) are in g/h; `a_alc` is the alcohol factor. The GI factor is `g = clip(peak(PADOVA_GI_REF) / peak(gi), PADOVA_GI_FACTOR_CLIP)` with `peak` the mode of the §5 carb gamma; when grams `m` at factor `g_m` arrive with `Q` grams still in the gut, `g_gi <- (Q g_gi + m g_m) / (Q + m)`.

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

The sensor reports Padova's interstitial glucose `IG = Gsc / Vg`, which trails plasma by the patient's time constant `1 / ksc` (7–20 min), times time-correlated multiplicative noise:

    ar_cgm      = NOISE_AR1_RHO_SENSOR * ar_cgm + NOISE_AR1_INNOV_SENSOR * N(0, CGM_NOISE_FRACTION)
    BG_observed = clip(IG * (1 + ar_cgm), BG_CLAMP_MIN, BG_CLAMP_MAX)

Multiplicative noise scales with BG, as real CGM MARD does. `NOISE_AR1_RHO_SENSOR = 0.92` (~42 min half-life; `NOISE_AR1_INNOV_SENSOR = sqrt(1 - 0.92^2)`) gives offsets that drift over 30-60 min, not white-noise spikes. Corrections, hypo detection and the exported CGM channel all read `BG_observed`, never true BG.


## Circadian and Delayed Glucose Production

The cortisol dawn surge and deep-sleep trough are Gaussians in g/h with per-patient amplitudes, added to `kp1`:

    dawn      = dawn_hgo_amplitude * exp(-0.5 ((hour - DAWN_HGO_PEAK_HOUR) / DAWN_HGO_SIGMA_HOURS)^2)
    night_dip = night_hgo_dip_amplitude * exp(-0.5 ((night_hour - NIGHT_HGO_DIP_HOUR) / NIGHT_HGO_DIP_SIGMA_HOURS)^2)

`meal_rebound` is the sum over active `meal_hgo_effects` of `magnitude * envelope_intensity`.

### Delayed-meal rebound

Each meal above `DELAYED_HGO_MEAL_THRESHOLD_GRAMS` schedules extra glucose production 3.5-5.5 h later, lasting 2.7-7.0 h, shaped by the trapezoidal `envelope_intensity()` with `DELAYED_HGO_RAMP_HOURS` ramps. It models amino-acid gluconeogenesis and the cortisol response behind nocturnal hyperglycemia after a large dinner:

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

- **Threshold.** `hypo_threshold` is sampled once per patient in `generate_patient` from its `skill_avg`; skilled patients act earlier. The gain is piecewise about `HYPO_THRESHOLD_SKILL_MID = 0.5` because `SKILL_MIN` / `SKILL_MAX` (0.15 / 0.98) are asymmetric about it, so the population spans `HYPO_THRESHOLD_MEDIAN ± HYPO_THRESHOLD_SKILL_SPAN` — 58.5 to 78.5 mg/dL, median 68.5 at median skill. The same value defines "low" wherever the patient acts on it.
- **Meal-bolus gate.** Before a meal bolus the patient glances at the CGM with probability `BOLUS_BG_CHECK_BASE_PROB + 0.05 * attentiveness` (0.95 to 0.999). On a glance the bolus is skipped below the threshold and scaled by `BOLUS_REDUCE_FACTOR_BASE + 0.3 * dosing_competence` within `BOLUS_REDUCE_MARGIN` (30 mg/dL) above it.
- **Projected deficit.** The deficit uses `projected_bg`, the recheck half of the rule of 15: still-absorbing rescue glucose is counted before more is eaten, and half the drop from still-acting bolus insulin is subtracted. One rescue covers the whole projected deficit, so a deep low is not treated in small, frequent doses. Only correction carbs count (meal carbs arrive with a bolus). `RESCUE_BELIEVED_RISE_PER_G` is the mg/dL per gram the patient believes. `awareness` reaches 0.89 at `SKILL_MAX` = 0.98, below its 0.90 limit. When `projected_bg >= hypo_threshold` the patient waits.
- **Rage eating.** With probability `RAGE_EAT_PROBABILITY_BASE * (1 - dosing_competence)`, `cob_consideration = 0` and the patient treats on the raw reading.
- **Alerts.** CGM alerts (`LOW_ALERT`, `URGENT_LOW_ALARM`) and severe hypo (BG_observed < `SEVERE_HYPO_THRESHOLD`) bypass the CGM check interval; a `SEVERE_HYPO_REFRACTORY_MIN` gate between back-to-back doses stops stacked carbs sawtoothing into post-correction hypers.
- **After a correction.** On MDI or a sensor-augmented pump, basal is scaled down along a sin² envelope, to `POST_HYPO_BASAL_SUSPEND_FACTOR` at its deepest, over `POST_HYPO_BASAL_SUSPEND_DURATION_HOURS` (pump-suspend / temp-basal analogue); overlapping envelopes combine as `1 − Π(1 − envelope)`. Patients with `skill_avg > HYPO_FOLLOWUP_SKILL_THRESHOLD` eat a slow-carb follow-up snack of `HYPO_FOLLOWUP_FRACTION × correction_grams`.

Hyper correction (BG_observed > eff_high_thresh):

    eff_high_thresh   = BG_HIGH_THRESHOLD - 25 * skill_avg
    iob_awareness     = 1 on a pump, else 0.7 + 0.3 * dosing_competence
    iob_consideration = IOB * correction_factor * iob_awareness
    adjusted_excess   = max(0, (BG_observed - BG_TARGET) - iob_consideration)
    correction_dose   = max(0.5, adjusted_excess / correction_factor * (1 + noise))
    urgency           = min(3, 1 + max(0, (BG_observed - BG_HIGH_THRESHOLD) / 50))
    patience          = patience_time / urgency

Subtracting insulin on board prevents stacked corrections. Urgency saturates at 3 (BG = 300), shortening patience for sustained highs. Above `RAGE_BOLUS_BG_THRESHOLD`, rage bolusing occurs with probability proportional to `(1.2 - dosing_competence)`.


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

The asymmetric thresholds (150 / 115) correct persistent hyperglycemia faster than mild hypoglycemia. The high path scales skill only partly, and `extreme_boost` speeds recovery when the 3-day or one-day mean exceeds 200; the low path scales fully by skill.


## Behavioral & Stochastic Features

Perturbations of the deterministic core toward a free-living patient.

### Per-step absorption noise

AR(1) multiplicative terms on Padova's gut and subcutaneous absorption rates. The carb sigma is 0, so its term is identically 0; the insulin sigma is fitted:

    ar_carb    ~ AR(1) of N(0, CARB_ABSORPTION_NOISE_SIGMA)      scales kmax, kmin, kabs
    ar_insulin ~ AR(1) of N(0, INSULIN_ABSORPTION_NOISE_SIGMA)   scales ka1, ka2

The logged curves never see absorption noise.

### Glucose-flux noise

An additive AR(1) term in g/h on `kp1`, independent of insulin, for glucose appearance and disposal the model lacks (counter-regulation, activity, unlogged intake):

    sigma_p  = FLUX_NOISE_SIGMA_G_PER_HR * exp(N(0, FLUX_NOISE_LOG_SIGMA))      per patient
    ar_flux  = FLUX_NOISE_RHO * ar_flux + sqrt(1 - FLUX_NOISE_RHO^2) * N(0, sigma_p)   per step

`EGP = max(0, ...)` clips the negative side once insulin suppresses production, so the term raises mean BG slightly. The constants are calibrated to per-subject distributions, over MetaboNet's open-loop pump (SAP) subjects, of four CGM statistics, against which simulated SAP patients are scored:

- share of 30-min-ahead change explained by a linear predictor on the past hour
- its 10–90% residual width
- lag-6 autocorrelation of 5-min deltas
- SDs of the first and second differences

`ar_flux` and the CGM's `ar_cgm` draw one value each per step from their own stream, `default_rng([NOISE_SEED_STREAM, seed])`. The patient, the plan and every behavioural draw on `self.rng` are independent of both, and deep copies of a simulator (the cache's tail arms) continue the same noise whatever dose each receives.

### Stress IS envelope

Stress events transiently raise IS (more resistant), with per-day probability `STRESS_PROBABILITY_BASE - STRESS_LIFESTYLE_WEIGHT * s4`:

    is_factor          ~ U(STRESS_IS_FACTOR_MIN, STRESS_IS_FACTOR_MAX)
    duration           ~ U(STRESS_DURATION_HOURS_MIN, STRESS_DURATION_HOURS_MAX)
    stress_envelope(t) = 1 + (is_factor - 1) * envelope_intensity(t; start, end, STRESS_IS_RAMP_HOURS)

### Alcohol suppression envelope

Drinking suppresses endogenous glucose production multiplicatively (`a_alc` on `kp1`, `kp2`, `kp3`) with onset delay, plateau and ramp-down, producing the nocturnal hypos after evening drinking:

    hgo_reduction ~ U(ALCOHOL_HGO_REDUCTION_MIN, ALCOHOL_HGO_REDUCTION_MAX)
    duration      ~ U(ALCOHOL_DURATION_HOURS_MIN, ALCOHOL_DURATION_HOURS_MAX)
    onset_delay   ~ U(ALCOHOL_ONSET_DELAY_HOURS_MIN, ALCOHOL_ONSET_DELAY_HOURS_MAX)
    alcohol_factor(t) = 1 - hgo_reduction * envelope_intensity(t; start+onset, start+onset+duration,
                                                                ALCOHOL_HGO_RAMP_HOURS)

### Trend-based anticipatory corrections

Attentive, skilled patients act on a BG trend before it crosses a threshold. Over the last `TREND_CORRECTION_WINDOW_STEPS` samples: a correction bolus when `trend > TREND_HIGH_RATE_THRESHOLD` near the upper band; a snack when `trend < TREND_LOW_RATE_THRESHOLD` near the lower band. The projected change over the next `2 * TREND_CORRECTION_WINDOW_STEPS` steps sizes the dose or carbs.

    trend = (window[-1] - window[0]) / (TREND_CORRECTION_WINDOW_STEPS - 1)   (mg/dL/step)

### Anomalous absorption events

With per-day probability `ANOMALOUS_EVENT_PROBABILITY`, the day's first meal absorbs slowly (delayed gastric emptying, unusual food):

    GI ~ U(0, ANOMALOUS_MEAL_GI_MAX)

### Rare event days

With per-day probability `RARE_EVENT_PROBABILITY`, dietary discipline (s1), dosing competence (s3) and lifestyle consistency (s4) degrade for the day; attentiveness (s2) does not. Models chaotic days (illness onset, travel, emotional events):

    skill_penalty ~ RARE_EVENT_SKILL_REDUCTION + U(0, 0.3)
    s_i(today)    = max(s_i - skill_penalty, 0.05)   for i in {1, 3, 4}


## Counterfactual tails

`cache_simulator.py` cuts every cached row at a boundary and continues it once per arm. The contract (geometry, arm order, dose distributions, array names) is `../polyphemus-common/SPEC/cache.md`; this section covers the simulator side.

`T1DMSimulator.behaviour_enabled = False` suppresses exactly three things in `generate()`: planning the day's events, activating pending ones, and `_check_and_correct`. Everything else runs: `_plan_day`, every curve and Padova input already injected, the pump's programmed basal, the Padova state and its parameter modulation, the CGM noise. The day still rolls over; `_today_wake_idx` and `_today_sleep_idx` shift by `STEPS_PER_DAY` instead of being re-drawn.

Each arm is a `copy.deepcopy` of the simulator at the boundary, so all four share one RNG state. No physiologic draw depends on blood glucose, so the arms stay in lockstep and differ only by the curve injected at tail step 0:

    delivered_bolus = gamma_curve(intended_units * site_factor, bolus_pk_for_dose(intended_units))
    logged_bolus    = delivered_bolus / site_factor
    true_carb       = gamma_curve(grams, gi_gamma_params(GI))
    logged_carb     = gamma_curve(guessed_grams, gi_gamma_params(guessed_GI))

`inject_bolus` and `inject_carbs` consume no randomness. The site factor (`_site_quality`) and carb guess (`_logged_carb`) are drawn once on a throwaway deep copy of the boundary simulator: the two bolus arms share one factor, the two carbohydrate arms one guess, and the boundary simulator's `rng` and `_log_rng` stay where the context ended, so arm 0 continues it exactly.


## Unit Conventions

All curve values are in "amount per step" units:

| Channel | Unit | Normalization |
| --- | --- | --- |
| Carb curves (true, and logged) | grams per step | sum of curve = total grams |
| Insulin curves | units per step | sum of curve = total units |
| `hgo`, `glucose_in`, `glucose_out` | grams per step | Padova EGP, EGP + Ra and uptake in mg/kg/min, times `BW * DT_MINUTES / 1000` |

`gamma_curve` and `basal_curve` normalize to `sum(values) = total_amount`; `gamma_curve` integrates across each step (see Carbohydrate Absorption Curves). `total_amount` is an amount, never a rate.
