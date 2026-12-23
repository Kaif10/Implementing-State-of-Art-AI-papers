# GPU run (Google Colab)

Console output of `experiment.py --device cuda` from one Colab GPU session on
2026-12-15, started from `scripts/gpu_speculative_decoding.ipynb` (96 new
tokens, temperature 0.7, 10 repeats per setting, draft lengths 1 to 8).

What is and is not here:

- The four text files are the printed tables of the four sweeps that finished,
  copied from the notebook's output with download progress bars and TensorFlow
  log lines removed.
- The session disconnected before the notebook finished, so the per-run JSON
  timings, the GPU model name, the 512-token sweep, the greedy-output check and
  the sampling check were not saved from the GPU. The notebook requests a T4.
- The greedy-output and sampling checks in `../hosted_cpu/` were run on CPUs.
