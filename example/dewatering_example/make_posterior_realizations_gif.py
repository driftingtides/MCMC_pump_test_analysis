#!/usr/bin/env python3
"""Animate individual posterior drawdown realizations against the observed pump-test data.

Does NOT re-run the model: reads the already-computed MCMC chain (mcmc_save.h5) and, for
each of N_SHOW posterior parameter draws (out of a 400-draw pool -- the same pool size
used elsewhere in this analysis, e.g. the cost-sweep sampling), runs the forward model
once (mcmc_core.fun_pump) to get its deterministic drawdown curve. No observation noise is
added -- each curve is exactly what a single deterministic calibration would report if
that draw's parameters happened to be "the" answer.

The point: a Bayesian posterior isn't one curve with an error bar bolted on -- it's a
population of individually-plausible deterministic runs. This animates that population
building up one realization at a time, then holds on the full ensemble.
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import io

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "main python files"))

from mcmc_core import (
    load_bounds,
    load_well_config,
    make_Q_at_data,
    make_ds_dt,
    make_tvec,
    makeQ_of_t,
    fun_pump,
)

import emcee

TEAL = "#0891A0"
INK = "#12232D"
GREY = "#9AAAB3"

POOL_SIZE = 400
N_SHOW = 400
REVEAL_MS = 140
FINAL_HOLD_MS = 8000
SEED = 42


def main():
    well_dir = (Path(__file__).resolve().parent / "mine_dewatering").resolve()
    original_dir = Path.cwd()
    try:
        os.chdir(well_dir)

        load_bounds(str(well_dir))  # not used for the forward model itself, kept for parity
        cfg = load_well_config("well_data.txt")

        obs_data = np.loadtxt(cfg.obs_filename)
        obs_time, obs_dd = obs_data[:, 0], obs_data[:, 1]
        q_data = np.loadtxt(cfg.q_filename)
        q_at_data = make_Q_at_data(obs_time, q_data)
        ds_dt_at_data = make_ds_dt(obs_time, obs_dd)

        reader = emcee.backends.HDFBackend("mcmc_save.h5")
        tau = reader.get_autocorr_time(tol=0)
        burnin = int(1 * np.max(tau))
        thin = int(1 * np.min(tau))
        flat_samples = reader.get_chain(discard=burnin, flat=True, thin=thin)
        print(f"Posterior chain: {flat_samples.shape[0]} samples after burn-in/thinning")

        rng = np.random.default_rng(SEED)
        pool_inds = rng.choice(len(flat_samples), size=min(POOL_SIZE, len(flat_samples)), replace=False)
        show_inds = pool_inds[:N_SHOW]

        curves = []
        for ind in show_inds:
            samp = flat_samples[ind]
            S, T = samp[0], samp[1]
            tvec = make_tvec(S, T, max(obs_time), cfg.r)
            Q = makeQ_of_t(tvec, q_data)
            model_dd, _ = fun_pump(samp[:4], Q, q_at_data, tvec, ds_dt_at_data, obs_time, cfg.r)
            curves.append((model_dd, samp))

        ymax = max(obs_dd.max(), max(c[0].max() for c in curves)) * 1.08

        fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=140)
        fig.patch.set_facecolor("white")

        def draw_frame(frame_idx):
            # frame_idx in [0, N_SHOW-1] reveals realizations one at a time; frame_idx ==
            # N_SHOW is the final summary frame (all realizations, no single one highlighted).
            ax.clear()
            is_summary = frame_idx == N_SHOW
            n_shown = N_SHOW if is_summary else frame_idx + 1

            for model_dd, _ in curves[: n_shown - 1]:
                ax.plot(obs_time, model_dd, color=GREY, lw=1.0, alpha=0.55, zorder=2)

            model_dd, samp = curves[n_shown - 1]
            highlight_color = "#B23B3B" if is_summary else TEAL
            ax.plot(obs_time, model_dd, color=highlight_color, lw=2.4, zorder=4)

            ax.plot(obs_time, obs_dd, "o", ms=5, color=INK, zorder=5, label="Observed")

            ax.set_xlabel("Time (days)")
            ax.set_ylabel("Drawdown (ft)")
            ax.set_ylim(0, ymax)
            ax.set_xlim(obs_time.min(), obs_time.max())
            ax.grid(alpha=0.25)

            if not is_summary:
                S, T = samp[0], samp[1]
                ax.set_title(
                    f"One posterior realization at a time  —  #{n_shown}/{N_SHOW}\n"
                    f"This draw: S = {S:.3f},  T = {T:.1f} ft²/day  —  a single deterministic run",
                    fontsize=11,
                )
            else:
                ax.set_title(
                    f"All {N_SHOW} deterministic realizations together\n"
                    "This spread of equally-plausible curves IS the posterior uncertainty",
                    fontsize=11,
                )

            handles = [
                plt.Line2D([], [], color=INK, marker="o", ls="", label="Observed drawdown"),
                plt.Line2D([], [], color=highlight_color, lw=2.2,
                           label="Final realization" if is_summary else "Current realization"),
            ]
            ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)
            fig.tight_layout()

        n_unique_frames = N_SHOW + 1  # reveals 0..N_SHOW-1, plus one summary frame
        pil_frames = []
        durations = []
        for frame_idx in range(n_unique_frames):
            draw_frame(frame_idx)
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            buf.seek(0)
            pil_frames.append(Image.open(buf).convert("RGB"))
            durations.append(FINAL_HOLD_MS if frame_idx == N_SHOW else REVEAL_MS)
        plt.close(fig)

        out_path = well_dir / "posterior_realizations.gif"
        pil_frames[0].save(
            out_path, save_all=True, append_images=pil_frames[1:],
            duration=durations, loop=0, optimize=False,
        )
        print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB, {n_unique_frames} frames)")

    finally:
        os.chdir(original_dir)


if __name__ == "__main__":
    main()