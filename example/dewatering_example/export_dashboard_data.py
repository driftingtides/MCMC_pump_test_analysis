#!/usr/bin/env python3
"""Export precomputed sweep/risk/QAQC results as a single JSON payload for the
interactive dashboard artifact. Reuses the exact functions in dewatering_analysis.py
so the dashboard numbers always match the paper figures -- this script performs no
independent calculation of its own.

Exports one payload per well in WELLS below, so the dashboard can switch between
multiple pump tests (each with its own MCMC posterior, prior sweep, and QAQC).
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "main python files"))

from mcmc_core import load_bounds, load_well_config
from dewatering_analysis import (
    run_pump_rate_sweep_predictions,
    run_prior_pump_rate_sweep_predictions,
    run_volume_price_risk_analysis,
    compute_deterministic_sweep,
    run_qaqc,
)

# (well_id, well_dir relative to repo root, display label)
WELLS = [
    (
        "cr226_synthetic",
        "example/dewatering_example/mine_dewatering",
        "CR-226 (synthetic teaching example)",
    ),
    (
        "cr15",
        "well CR-15",
        "CR-15 (field pump test)",
    ),
    (
        "cr230",
        "well CR-230",
        "CR-230 (field pump test, wide posterior)",
    ),
]


def subsample_cost_samples(cost_samples_usd, n_keep=400, seed=0):
    """cost_samples_usd: (n_volumes, n_samp) in USD -> (n_volumes, n_keep) in kUSD."""
    rng = np.random.default_rng(seed)
    n_volumes, n_samp = cost_samples_usd.shape
    if n_samp <= n_keep:
        idx = np.arange(n_samp)
    else:
        idx = rng.choice(n_samp, size=n_keep, replace=False)
    return (cost_samples_usd[:, idx] / 1.0e3).round(2).tolist()


def parse_qaqc_summary(path):
    stats = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if ":" not in line:
                continue
            label, _, value = line.partition(":")
            label = label.strip().lower()
            value = value.strip()
            try:
                num = float(value.split()[0].rstrip("%"))
            except ValueError:
                continue
            if "rmse (ft)" in label:
                stats["rmse_ft"] = num
            elif "bias" in label:
                stats["bias_ft"] = num
            elif "relative rmse" in label:
                stats["rel_rmse_pct"] = num
            elif "max abs residual" in label:
                stats["max_abs_resid_ft"] = num
            elif "std of residuals" in label:
                stats["std_resid_ft"] = num
            elif "coverage" in label:
                stats["pp_coverage_pct"] = num
    return stats


def build_target_risk_table(risk_results):
    return [
        {
            "requested_volume": round(float(rv), 3),
            "modeled_volume": round(float(mv), 3),
            "prob_success": round(float(ps), 4),
            "risk": round(float(rk), 4),
        }
        for rv, mv, ps, rk in zip(
            risk_results["requested_target_volumes_million_m3"],
            risk_results["modeled_target_volumes_million_m3"],
            risk_results["target_success_prob"],
            risk_results["target_failure_risk"],
        )
    ]


def build_well_payload(well_dir, well_label):
    well_dir = Path(well_dir).resolve()
    bounds = load_bounds(str(well_dir))
    cfg = load_well_config("well_data.txt")

    sweep = run_pump_rate_sweep_predictions(cfg, n_samp=400)
    default_price_threshold_kusd = float(np.quantile(sweep["cost_q70_kusd"], 0.8))
    default_target_volumes = np.quantile(sweep["annual_volume_million_m3"], [0.6, 0.8, 0.9])

    risk_post = run_volume_price_risk_analysis(
        sweep,
        price_threshold_kusd=default_price_threshold_kusd,
        target_annual_volume_million_m3=default_target_volumes,
    )

    prior_sweep = run_prior_pump_rate_sweep_predictions(cfg, bounds, sweep, n_samp=2000)
    risk_prior = run_volume_price_risk_analysis(
        prior_sweep,
        price_threshold_kusd=default_price_threshold_kusd,
        target_annual_volume_million_m3=default_target_volumes,
        output_suffix="_prior",
        distribution_label="Prior",
    )

    det_cost_kusd, det_energy_mwh, map_params = compute_deterministic_sweep(
        cfg, sweep["pump_rates_ft3_day"]
    )

    ts = run_qaqc(cfg, map_params)
    qaqc = parse_qaqc_summary("qaqc_summary.txt")

    timeseries = {
        "obs_time_days": np.round(ts["obs_time"], 4).tolist(),
        "obs_dd_ft": np.round(ts["obs_dd"], 3).tolist(),
        "map_dd_ft": np.round(ts["map_dd"], 3).tolist(),
        "pp_lo_ft": np.round(ts["pp_lo"], 3).tolist() if ts["pp_lo"] is not None else None,
        "pp_hi_ft": np.round(ts["pp_hi"], 3).tolist() if ts["pp_hi"] is not None else None,
        "pp_med_ft": np.round(ts["pp_med"], 3).tolist() if ts["pp_med"] is not None else None,
        # step-function pumping schedule: [start_time_days, rate_ft3_per_day] pairs
        "q_steps": np.round(ts["q_data"], 4).tolist(),
    }

    decile_pcts = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    posterior_cost_deciles = {
        f"p{p}": np.round(sweep["cost_deciles_kusd"][:, i], 2).tolist()
        for i, p in enumerate(decile_pcts)
    }
    posterior_energy_deciles = {
        f"p{p}": np.round(sweep["energy_deciles_kwh"][:, i] / 1.0e3, 2).tolist()
        for i, p in enumerate(decile_pcts)
    }

    # Recompute prior decile bands directly (run_prior_pump_rate_sweep_predictions only
    # returns p10/50/90) using the same cost sample matrix.
    prior_cost_samples_kusd = prior_sweep["annual_cost_samples_usd"] / 1.0e3
    prior_cost_deciles = {
        f"p{p}": np.round(np.percentile(prior_cost_samples_kusd, p, axis=1), 2).tolist()
        for p in decile_pcts
    }

    price_levels_kusd = np.linspace(
        max(0.0, np.percentile(sweep["annual_cost_samples_usd"] / 1.0e3, 0.5)),
        min(np.percentile(sweep["annual_cost_samples_usd"] / 1.0e3, 99.5), 20.0 * default_price_threshold_kusd),
        60,
    )
    prob_grid = np.array(
        [np.mean(sweep["annual_cost_samples_usd"] / 1.0e3 <= level, axis=1) for level in price_levels_kusd]
    )

    return {
        "meta": {
            "well_label": well_label,
            "electricity_cost_usd_per_kwh": cfg.elec_cost,
            "pump_hours_per_year": cfg.pump_hr_year,
            "pump_duration_days": cfg.pump_duration,
            "pump_efficiency": cfg.pump_E,
            "well_radius_ft": cfg.r,
            "screened_interval_ft": cfg.screen_intvl,
            "depth_to_water_ft": cfg.d_to_water,
            "total_well_depth_ft": cfg.d_total_well,
            "piping_diameter_ft": cfg.pipe_D,
            "hazen_williams_c": cfg.hazen,
            "porosity": cfg.por,
            "default_price_threshold_kusd": round(default_price_threshold_kusd, 2),
            "map_params": {
                "S": float(map_params[0]),
                "T_ft2_per_day": float(map_params[1]),
                "ln_C": float(map_params[2]),
                "p_exponent": float(map_params[3]),
            },
        },
        "qaqc": qaqc,
        "timeseries": timeseries,
        "posterior_params": {
            "S": np.round(sweep["posterior_param_subsample"][:, 0], 5).tolist(),
            "T_ft2_per_day": np.round(sweep["posterior_param_subsample"][:, 1], 3).tolist(),
            "ln_C": np.round(sweep["posterior_param_subsample"][:, 2], 3).tolist(),
            "p_exponent": np.round(sweep["posterior_param_subsample"][:, 3], 3).tolist(),
        },
        "volumes_million_m3": np.round(sweep["annual_volume_million_m3"], 4).tolist(),
        "pump_rates_ft3_day": np.round(sweep["pump_rates_ft3_day"], 2).tolist(),
        "posterior": {
            "cost_deciles_kusd": posterior_cost_deciles,
            "energy_deciles_mwh": posterior_energy_deciles,
            "cost_samples_kusd": subsample_cost_samples(sweep["annual_cost_samples_usd"], n_keep=400, seed=1),
        },
        "prior": {
            "cost_deciles_kusd": prior_cost_deciles,
            "cost_samples_kusd": subsample_cost_samples(prior_sweep["annual_cost_samples_usd"], n_keep=400, seed=2),
        },
        "deterministic": {
            "cost_kusd": np.round(det_cost_kusd, 2).tolist(),
            "energy_mwh": np.round(det_energy_mwh, 2).tolist(),
        },
        "risk": {
            "posterior": {
                "price_levels_kusd": np.round(price_levels_kusd, 2).tolist(),
                "prob_grid": np.round(prob_grid, 4).tolist(),
                "success_prob": np.round(risk_post["success_prob"], 4).tolist(),
                "failure_risk": np.round(risk_post["failure_risk"], 4).tolist(),
                "targets": build_target_risk_table(risk_post),
            },
            "prior": {
                "success_prob": np.round(risk_prior["success_prob"], 4).tolist(),
                "failure_risk": np.round(risk_prior["failure_risk"], 4).tolist(),
                "targets": build_target_risk_table(risk_prior),
            },
        },
    }


def main():
    original_dir = Path.cwd()
    wells_out = []
    try:
        for well_id, rel_dir, label in WELLS:
            well_dir = (REPO_ROOT / rel_dir).resolve()
            print("=" * 76)
            print(f"Building payload for {label} ({well_dir}) ...")
            os.chdir(well_dir)
            payload = build_well_payload(well_dir, label)
            payload["id"] = well_id
            wells_out.append(payload)
    finally:
        os.chdir(original_dir)

    combined = {
        "wells": wells_out,
        "default_well": WELLS[0][0],
    }

    out_path = Path(__file__).resolve().parent / "dashboard_data.json"
    with open(out_path, "w") as fh:
        json.dump(combined, fh)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()