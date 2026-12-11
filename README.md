# T1DM Patient Behavior Simulator

A seed-driven generator of synthetic Type 1 Diabetes CGM data. It models what a patient eats, doses and corrects, and runs that behaviour through the UVA/Padova glucose-insulin model. Built to pretrain blood glucose forecasting models.

> [!CAUTION]
> **Research and educational use only.** This is a synthetic-data generator, not a medical device, and it is not clinically validated. Its output is artificial and **must not** be used for medical, diagnostic or treatment decisions, to calculate or adjust insulin doses, or to guide diabetes management. For medical advice, consult a qualified healthcare professional. Provided "as is", without warranty of any kind; the authors accept no liability for any use.

![Visualizer](screenshots/t1dm_seed42_36h.png)


## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="screenshots/architecture-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="screenshots/architecture.png">
  <img alt="Architecture diagram" src="screenshots/architecture.png">
</picture>

A seed fixes the patient. A day planner turns the patient's skills into events, which drive UVA/Padova. Dotted arrows are feedback: the patient and the AID controller act on the CGM, not on true BG, and sustained highs raise insulin resistance. Source: `screenshots/architecture.tex`.


## Model

- **Physiology**: UVA/Padova 2008 (`padova.py`), a numba port of simglucose's model, 1-minute RK4. Patients are drawn from a population fitted to simglucose's 10 adults; therapy settings (basal, ICR, CF) are derived from each patient's parameters and scattered by skill.
- **Modulators**: insulin resistance (diurnal, stress, illness, meals, glucotoxicity) divides `Vmx` and `kp3`; dawn, night dip, meal rebound and an AR(1) glucose-flux disturbance add to `kp1`; alcohol suppresses liver output. There is no glucagon counter-regulation.
- **Skills**: four correlated traits (diet, attentiveness, dosing, lifestyle) set meal sizes and timing, carb-count error, bolus timing, CGM check frequency and correction behaviour.
- **Modality**: MDI, sensor-augmented pump or AID. AID runs a predictive temp-basal controller; some controllers also auto-bolus.
- **Hypo handling**: a per-patient low threshold, CGM low and urgent-low alerts, and rule-of-15 rescues sized to the projected deficit.
- **Logs vs truth**: exported carbs and insulin are what the patient logged, with guessed grams and GI; the `*_true` channels are what BG runs on.
- **Fit**: behaviour constants tagged `[FIT]` are fitted to per-subject MetaboNet metrics by modality (`diff/fit_behaviour.py`).

The CGM reads interstitial glucose with AR(1) noise. Exported BG is clamped to 1-400 mg/dL. Equations: [`docs/math.md`](docs/math.md).


## Usage

Python 3.10+.

```bash
pip install numpy numba scipy pygame pytest
python visualizer.py --seed 7 --hours 48
```

```python
from simulator import T1DMSimulator

sim = T1DMSimulator(seed=42)
step = sim.generate()            # one 5-minute step
data = sim.generate_hours(72)    # dict of numpy arrays
print(sim.get_patient_summary())
```

Trajectory cache for T1DMAI (needs `blosc2`); the format is `../T1DMCOMMON/SPEC/cache.md`:

```bash
python cache_simulator.py --out-dir simulator_cache --pool-size 50000
python cache_simulator.py --out-dir cache_aid --pool-size 50000 --modality aid
```

`--modality` is `mixed` (default), `mdi`, `sap` or `aid`.


## Visualizer keys

```
SPACE       generate 24 h       R          random reseed
1-9         toggle curve        A          toggle all
Left/Right  scroll              +/-        zoom
HOME/END    jump to start/end   F          text size
S           screenshot          Q/ESC      quit
```


## Tests

```bash
python -m pytest tests/
```


## References

- Dalla Man, C., Rizza, R. A., and Cobelli, C. *Meal Simulation Model of the Glucose-Insulin System.* IEEE TBME 54(10), 1740-1749 (2007). doi:10.1109/TBME.2007.893506
- Xie, J. *simglucose* (2018). <https://github.com/jxx123/simglucose>. `scripts/validate_padova.py` checks `padova.py` against it.


## Related projects

- [T1DMAI](https://github.com/0xdeadf1sh/T1DMAI): trains and exports the forecasting model on this simulator's output.
- [T1DMDROID](https://github.com/0xdeadf1sh/T1DMDROID): Android app that runs the model on a live CGM feed.


## License

Copyright 2026 0xdeadf1sh

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
