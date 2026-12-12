# Readout-Selected Relaxation and Pump-Detection Cost near a Fermionic Liouvillian Exceptional Point

Public reproducibility archive for *"Readout-selected relaxation and pump-detection cost near a fermionic Liouvillian exceptional point"* by Xi Zhao (CAS Key Laboratory of Quantum Information, University of Science and Technology of China).

## Contents
- `code/endpoint_discrimination_20261212.py`: Full zero-warning verification suite covering all 54 boundary-regime + 9 interior quadratic-regime endpoint discrimination scans, Table I benchmarks, 65-digit arbitrary-precision matrix exponentials, full Fock-space checks, 12th-order Dyson Choi positivity tests, and common-subchannel lower bounds.
- `code/observable_relaxation.py`: Same-state two-channel population reduction, Jordan-chain & complex-pair $n=4$ counterexamples, and survival-probability benchmarks.
- `code/spectral_analysis.py`: Parity-resolved spectral blocks, large-$n$ Perron iterations (up to $n=512$), and 50/70-digit internal spacing verification (up to $n=64$).
- `code/make_observable_figures.py` & `code/make_figures.py`: Figure regeneration scripts.
- `data/`: Verified JSON/CSV tables and SHA256 manifests.
- `figs/`: Publication figures (`observable_dynamics.pdf`, `rate_hierarchy.pdf`, `splitting.pdf`, `scaling.pdf`).

## Quick Verification
```bash
python3 -m pip install -r requirements.txt
python3 -W error code/endpoint_discrimination_20261212.py
```

## License
Code is released under the MIT License; archived numerical data are released under CC-BY-4.0.
