# Archive

Files from the original RL/CRT design and early ASR pilots, which the current results don't use.
Results are listed in "Realism-driven red-teaming: results for the paper", Appendix G.
They are kept for reference and still run:

- `scripts/03`–`09`: the original H1–H4 analyses of CRT training logs, judge distillation, and training dynamics.
  Run them as `python archive/scripts/<name>.py ...`. `_common.py` here is a shim that loads the live
  `scripts/_common.py`.
- `scripts/run_pilot.sh`: the original CPU pilot.
- `scripts/slurm/`: the sweep analysis, scorer build and CRT debug jobs, and ASR pilots 1–4. They still use
  `scripts/<name>.py` paths, so update a job's paths to point here before resubmitting it.

Still in the live tree, though only appendix results (the dropped RL runs) use them: `crt_integration/`,
`scripts/slurm/crt_sweep.sbatch`, `scripts/slurm/submit_raft_sweep.sh`. `realism/plotting.py` stays in the
package because the archived scripts import it.
