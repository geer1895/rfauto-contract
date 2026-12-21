# Public Physical Adjudication Corpus (`tests/corpus/`)

Inspired by formal contract verification `peer_bench` suites, this directory holds curated regression fixtures split into three strict buckets:

1. **`HOLDS`** — Physically legitimate simulated & measured RF devices (must yield **0% false-positive convictions** under Tier 1 / Tier 2 bounds and default forensics).
2. **`VIOLATED`** — Adversarial "poison" fixtures (lossless matched 3-port, passive gain `+1 dB`, exceeding Bode-Fano by `3 dB`, single-stage gain exceeding MAG by `3 dB`, undersampled hidden notch, dual-solver port-flip / false convergence — must yield **100% detection**).
3. **`OUT_OF_SCOPE`** — Underspecified or out-of-regime contracts (patch antenna missing ground-plane envelope declaration, wideband 40% FBW filter under Cohn narrowband loss, arbitrary load without canonical RC/RL under analytical Bode-Fano — must yield **100% honest abstention**).

To be populated and verified across Milestones M1 and M2.
