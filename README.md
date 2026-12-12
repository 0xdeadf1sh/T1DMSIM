<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="T1DMSIM" src="assets/banner-light.svg" width="100%">
</picture>

**A seed-driven Type 1 Diabetes patient simulator that generates synthetic CGM data for pretraining glucose forecasting models.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![Physiology: UVA/Padova 2008](https://img.shields.io/badge/physiology-UVA%2FPadova%202008-8250df.svg)](#references)
[![JIT: numba](https://img.shields.io/badge/JIT-numba-00a3e0.svg)](https://numba.pydata.org/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0a9edc.svg)](#tests)

[Highlights](#highlights) | [Quick start](#quick-start) | [Architecture](#architecture) | [Model](#model) | [Usage](#usage) | [Citation](#citation)

</div>

> [!CAUTION]
> Research use only: not a medical device, not clinically validated, and never to be used for treatment or insulin-dosing decisions.

<div align="center">
  <a href="assets/hero.mp4"><img alt="Visualizer: two simulated days unfolding for seed 42" src="assets/hero.gif" width="100%"></a>
  <br>
  <sub>Seed 42, an AID patient, 48 h. Green: CGM reading. Orange: logged carbs. Blue: logged insulin. Dim lines: the true amounts behind each log. Red dots: readings below 70 mg/dL.</sub>
</div>


## Highlights

- **Behaviour drives physiology.** A day planner decides what is eaten, dosed and corrected; UVA/Padova turns those inputs into blood glucose.
- **One seed, one patient.** The seed fixes the patient, their therapy and every event. Same seed, same trace.
- **Logs differ from truth.** Exported carbs and insulin are what the patient logged; the `*_true` channels are what glucose runs on.
- **Three therapies.** MDI, sensor-augmented pump, and AID with a predictive temp-basal controller.
- **Fitted to real cohorts.** Behaviour constants tagged `[FIT]` are fitted to per-subject MetaboNet metrics by modality.
- **Built for training.** `cache_simulator.py` writes compressed trajectory pools with counterfactual dose arms for T1DMAI.


## Quick start

Python 3.10+.

```bash
git clone https://github.com/0xdeadf1sh/T1DMSIM.git
cd T1DMSIM
pip install numpy numba pygame pytest
python visualizer.py --seed 7 --hours 48
```

```python
from simulator import T1DMSimulator

sim = T1DMSimulator(seed=42)
step = sim.generate()            # one 5-minute step
data = sim.generate_hours(72)    # dict of numpy arrays
print(sim.get_patient_summary())
```


## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="screenshots/architecture-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="screenshots/architecture.png">
  <img alt="Architecture diagram" src="screenshots/architecture.png">
</picture>

A seed fixes the patient. A day planner turns the patient's skills into events, which drive UVA/Padova. Dotted arrows are feedback: the patient and the AID controller act on the CGM, not on true BG, and sustained highs raise insulin resistance. Source: `screenshots/architecture.tex`.


## Model

| Component | Description |
| --- | --- |
| Physiology | UVA/Padova 2008 (`padova.py`), a numba port of simglucose's model, 1-minute RK4. Patients are drawn from a population fitted to simglucose's 10 adults. Basal, ICR and CF are derived from each patient's parameters and scattered by skill. |
| Modulators | Insulin resistance (diurnal, stress, illness, meals, glucotoxicity) divides `Vmx` and `kp3`. Dawn, night dip, meal rebound and an AR(1) glucose-flux disturbance add to `kp1`. Alcohol suppresses liver output. There is no glucagon counter-regulation. |
| Skills | Four correlated traits (diet, attentiveness, dosing, lifestyle) set meal sizes and timing, carb-count error, bolus timing, CGM check frequency and correction behaviour. |
| Modality | MDI, sensor-augmented pump or AID. AID runs a predictive temp-basal controller; some controllers also auto-bolus. |
| Hypo handling | A per-patient low threshold, CGM low and urgent-low alerts, and rule-of-15 rescues sized to the projected deficit. |
| Logs vs truth | Exported carbs and insulin are what the patient logged, with guessed grams and GI. The `*_true` channels are what BG runs on. |
| Fit | Behaviour constants tagged `[FIT]` are fitted to per-subject MetaboNet metrics by modality (`diff/fit_behaviour.py`). |

The CGM reads interstitial glucose with AR(1) noise. Exported BG is clamped to 1-400 mg/dL. Equations: [`docs/math.md`](docs/math.md).


## Usage

### Trajectory cache

The cache feeds T1DMAI and needs `blosc2`. Its format is [T1DMCOMMON `SPEC/cache.md`](https://github.com/0xdeadf1sh/T1DMCOMMON/blob/main/SPEC/cache.md).

```bash
python cache_simulator.py --out-dir simulator_cache --pool-size 50000
python cache_simulator.py --out-dir cache_aid --pool-size 50000 --modality aid
```

`--modality` is `mixed` (default), `mdi`, `sap` or `aid`.

### Visualizer keys

```
SPACE       generate 24 h       R          random reseed
1-9         toggle curve        A          toggle all
Left/Right  scroll              +/-        zoom
HOME/END    jump to start/end   F          text size
S           screenshot          Q/ESC      quit
```

### Tests

```bash
python -m pytest tests/
```


## References

- Dalla Man, C., Rizza, R. A., and Cobelli, C. *Meal Simulation Model of the Glucose-Insulin System.* IEEE TBME 54(10), 1740-1749 (2007). doi:10.1109/TBME.2007.893506
- Xie, J. *simglucose* (2018). <https://github.com/jxx123/simglucose>. `scripts/validate_padova.py` checks `padova.py` against it.


## Related projects

- [T1DMAI](https://github.com/0xdeadf1sh/T1DMAI): trains and exports the forecasting model on this simulator's output.
- [T1DMDROID](https://github.com/0xdeadf1sh/T1DMDROID): Android app that runs the model on a live CGM feed.
- [T1DMCOMMON](https://github.com/0xdeadf1sh/T1DMCOMMON): specifications shared across the suite.


## Citation

```bibtex
@software{t1dmsim2026,
  author = {0xdeadf1sh},
  title  = {{T1DMSIM}: A Behavioural Type 1 Diabetes Patient Simulator on the {UVA/Padova} Model},
  year   = {2026},
  url    = {https://github.com/0xdeadf1sh/T1DMSIM}
}
```


## License

Copyright 2026 0xdeadf1sh

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
