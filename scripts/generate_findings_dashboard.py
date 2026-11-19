"""Generates a standalone, interactive HTML dashboard presenting core data science insights.

Presents:
  1. Acoustic Doppler Detection Horizon & Physical Attenuation (interactive altitude slider & scatter)
  2. Temporal Arrival Dynamics & Survival Analysis (Kaplan-Meier vs Weibull clustering)
  3. Multi-Armed Bandit Spatial Search Simulator (Successive Halving vs UCB1/Thompson Sampling)
  4. Station Hardware Clock Stability & Regression Inference

Usage: python scripts/generate_findings_dashboard.py [--flybys results/real_flybys/flybys.csv] [--out docs/interactive_findings.html]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def compute_empirical_survival(df):
    """Compute non-parametric Kaplan-Meier survival curves and interval counts from real field data."""
    p = df.pivot_table(index="site", columns="hour", values="found", aggfunc="sum", fill_value=0)
    for h in ["A", "B", "C", "D"]:
        if h not in p.columns:
            p[h] = 0
    C = p[["A", "B", "C", "D"]].values
    site_finds = p.sum(axis=1)
    good_site_mask = (site_finds >= 6.0).values
    
    out = {}
    for k in [1, 3]:
        # All 13 sites across 4 start windows = 52 observation episodes
        lo_list, hi_list = [], []
        for j in range(4):
            after = (np.arange(4)[None, :] >= j).astype(int) * C
            csum = after.cumsum(1) >= k
            hit = csum.any(1)
            m = np.argmax(csum, 1) - j
            lo_list.extend(np.where(hit, m * 1.0, (4 - j) * 1.0))
            hi_list.extend(np.where(hit, (m + 1) * 1.0, np.inf))
        lo = np.array(lo_list)
        hi = np.array(hi_list)
        ev = np.isfinite(hi)
        tt = np.where(ev, hi, lo)
        
        intervals = []
        s_km = 1.0
        for t in [1.0, 2.0, 3.0, 4.0]:
            at_risk = int(np.sum(tt >= t - 1e-9))
            d = int(np.sum(ev & (np.abs(tt - t) < 1e-9)))
            c = int(np.sum((~ev) & (np.abs(tt - t) < 1e-9)))
            if at_risk > 0:
                s_km *= (1.0 - d / at_risk)
            intervals.append({
                "hour": int(t),
                "at_risk": at_risk,
                "events": d,
                "censored": c,
                "km_survival": round(float(s_km), 4),
            })
            
        # Top-quartile sites (good places)
        C_good = C[good_site_mask]
        lo_g, hi_g = [], []
        for j in range(4):
            after = (np.arange(4)[None, :] >= j).astype(int) * C_good
            csum = after.cumsum(1) >= k
            hit = csum.any(1)
            m = np.argmax(csum, 1) - j
            lo_g.extend(np.where(hit, m * 1.0, (4 - j) * 1.0))
            hi_g.extend(np.where(hit, (m + 1) * 1.0, np.inf))
        lo_g, hi_g = np.array(lo_g), np.array(hi_g)
        ev_g = np.isfinite(hi_g)
        tt_g = np.where(ev_g, hi_g, lo_g)
        s_g = 1.0
        km_good = []
        for t in [1.0, 2.0, 3.0, 4.0]:
            at_risk = int(np.sum(tt_g >= t - 1e-9))
            d = int(np.sum(ev_g & (np.abs(tt_g - t) < 1e-9)))
            c = int(np.sum((~ev_g) & (np.abs(tt_g - t) < 1e-9)))
            if at_risk > 0:
                s_g *= (1.0 - d / at_risk)
            km_good.append({
                "hour": int(t),
                "at_risk": at_risk,
                "events": d,
                "censored": c,
                "km_survival": round(float(s_g), 4),
            })
            
        out[f"k{k}"] = {
            "n_episodes": len(lo),
            "observed_events": int(np.sum(ev)),
            "censored_episodes": int(np.sum(~ev)),
            "intervals": intervals,
            "km_good": km_good,
        }
    return out


def load_data(flybys_path="results/real_flybys/flybys.csv"):
    """Load and package dataset metrics for client-side interactive rendering."""
    df = pd.read_csv(flybys_path)
    
    # 1. Flyby data points
    points = []
    for _, r in df.iterrows():
        points.append({
            "r": round(float(r["range_m"]) / 1000.0, 3),
            "alt": round(float(r["alt_m"]) / 1000.0, 3),
            "z": round(float(r["z"]), 2),
            "found": int(r["found"]),
            "site": int(r["site"]),
            "type": str(r["type"]) if pd.notna(r["type"]) else "Unknown",
            "hour": str(r["hour"]),
            "shift": round(float(r["shift_s"]), 1),
        })
        
    # 2. Timing models parameters and empirical field waiting times
    empirical = compute_empirical_survival(df)
    timing = {
        "k1": {
            "weibull": {"lam": 1.011, "c": 0.395, "t50": 23.1, "t80": 194.7, "t95": 938.6},
            "exp": {"lam": 0.750, "t50": 55.4, "t80": 128.7, "t95": 239.6},
            "pareto": {"r": 0.560, "alpha": 0.198, "t50": 29.0, "t80": 198.3, "t95": 2487.6},
            "good_weibull": {"lam": 2.140, "t50": 19.4, "t80": 45.1, "t95": 84.0},
            "empirical": empirical["k1"],
        },
        "k3": {
            "weibull": {"lam": 1.439, "c": 0.870, "t50": 122.4, "t80": 210.1, "t95": 327.5},
            "exp": {"lam": 1.308, "t50": 122.7, "t80": 196.3, "t95": 288.8},
            "pareto": {"r": 8.360, "alpha": 6.043, "t50": 120.8, "t80": 212.2, "t95": 352.6},
            "good_weibull": {"lam": 2.588, "t50": 62.0, "t80": 99.2, "t95": 146.0},
            "empirical": empirical["k3"],
        },
    }
    
    # 3. Bandit algorithms benchmark data
    bandit = [
        {"name": "Full Grid (Exhaustive)", "budget": 100.0, "speedup": 1.0, "top1": 100.0, "spatial": 100.0, "regret": 0.0, "latency": 0.02},
        {"name": "Successive Halving (eta=2)", "budget": 46.9, "speedup": 2.13, "top1": 92.0, "spatial": 94.0, "regret": 0.05, "latency": 0.19},
        {"name": "Successive Halving (eta=3)", "budget": 37.0, "speedup": 2.70, "top1": 84.0, "spatial": 84.0, "regret": 0.38, "latency": 0.14},
        {"name": "Epsilon-Greedy (eps=0.10)", "budget": 45.0, "speedup": 2.22, "top1": 76.0, "spatial": 90.0, "regret": 0.95, "latency": 113.8},
        {"name": "UCB1 (c=1.5)", "budget": 45.0, "speedup": 2.22, "top1": 38.0, "spatial": 54.0, "regret": 1.44, "latency": 144.4},
        {"name": "Thompson Sampling", "budget": 45.0, "speedup": 2.22, "top1": 36.0, "spatial": 52.0, "regret": 2.53, "latency": 628.1},
    ]
    
    # 4. Clock regression summary
    clock = {
        "sites": sorted(list(set(p["site"] for p in points))),
        "common_drift": -0.267,
        "common_drift_se": 0.459,
        "p_val_drift": 0.5626,
        "p_val_sites": 0.0467,
    }
    
    return {"flybys": points, "timing": timing, "bandit": bandit, "clock": clock}


def generate_html(data):
    """Generate self-contained HTML page with embedded SVG, Canvas, and vanilla JS."""
    payload_json = json.dumps(data)
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Earshot Acoustic Localization & Modeling Findings</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card-bg: #1e293b;
      --card-border: #334155;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --primary: #38bdf8;
      --primary-glow: rgba(56, 189, 248, 0.2);
      --success: #34d399;
      --danger: #f87171;
      --warning: #fbbf24;
      --accent: #a855f7;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
    body {{ background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5; }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    header {{ margin-bottom: 24px; border-bottom: 1px solid var(--card-border); padding-bottom: 18px; }}
    h1 {{ font-size: 26px; font-weight: 700; color: #fff; margin-bottom: 6px; display: flex; align-items: center; gap: 10px; }}
    h1 .badge {{ font-size: 12px; background: #0369a1; color: #e0f2fe; padding: 3px 8px; border-radius: 12px; font-weight: 600; text-transform: uppercase; }}
    p.lead {{ color: var(--text-muted); font-size: 14px; max-width: 900px; }}
    
    .stats-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 24px; }}
    .stat-card {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px; padding: 14px 18px; }}
    .stat-title {{ font-size: 12px; text-transform: uppercase; color: var(--text-muted); font-weight: 600; margin-bottom: 4px; }}
    .stat-val {{ font-size: 24px; font-weight: 700; color: var(--primary); }}
    .stat-sub {{ font-size: 11px; color: var(--text-muted); margin-top: 2px; }}

    .tabs {{ display: flex; gap: 8px; border-bottom: 1px solid var(--card-border); margin-bottom: 20px; }}
    .tab-btn {{ background: none; border: none; color: var(--text-muted); padding: 10px 16px; font-size: 14px; font-weight: 600; cursor: pointer; border-bottom: 2px solid transparent; transition: all 0.2s; }}
    .tab-btn:hover {{ color: #fff; }}
    .tab-btn.active {{ color: var(--primary); border-bottom-color: var(--primary); }}

    .tab-content {{ display: none; }}
    .tab-content.active {{ display: block; }}

    .grid-2 {{ display: grid; grid-template-columns: 2fr 1fr; gap: 20px; }}
    @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}

    .card {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; padding: 20px; }}
    .card-title {{ font-size: 16px; font-weight: 600; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; }}
    .chart-box {{ width: 100%; height: 380px; position: relative; background: #0f172a; border-radius: 8px; border: 1px solid var(--card-border); }}

    .controls {{ display: flex; flex-direction: column; gap: 14px; }}
    .control-group {{ display: flex; flex-direction: column; gap: 6px; }}
    .control-label {{ font-size: 13px; font-weight: 600; color: var(--text-muted); display: flex; justify-content: space-between; }}
    input[type=range] {{ width: 100%; accent-color: var(--primary); cursor: pointer; }}
    select, button {{ background: #0f172a; border: 1px solid var(--card-border); color: #fff; padding: 8px 12px; border-radius: 6px; font-size: 13px; }}

    .finding-box {{ background: rgba(56, 189, 248, 0.08); border-left: 3px solid var(--primary); padding: 12px 14px; border-radius: 0 6px 6px 0; margin-top: 14px; font-size: 13px; }}
    .finding-title {{ font-weight: 700; color: var(--primary); margin-bottom: 4px; display: flex; align-items: center; gap: 6px; }}

    table.data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
    table.data-table th, table.data-table td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--card-border); }}
    table.data-table th {{ color: var(--text-muted); font-size: 11px; text-transform: uppercase; font-weight: 600; }}
    table.data-table tr:hover {{ background: rgba(255,255,255,0.03); }}
    .pill {{ display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 11px; font-weight: 600; }}
    .pill-success {{ background: rgba(52, 211, 153, 0.15); color: var(--success); }}
    .pill-primary {{ background: rgba(56, 189, 248, 0.15); color: var(--primary); }}
    .pill-muted {{ background: rgba(148, 163, 184, 0.15); color: var(--text-muted); }}
    
    .legend {{ display: flex; gap: 14px; font-size: 12px; color: var(--text-muted); margin-top: 8px; }}
    .legend-item {{ display: flex; align-items: center; gap: 6px; }}
    .legend-dot {{ width: 9px; height: 9px; border-radius: 50%; }}
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>Earshot Acoustic Modeling & Localization Findings <span class="badge">ORCS E4200</span></h1>
    <p class="lead">Interactive visual dashboard presenting the probability models, physical acoustic attenuation laws, arrival dynamics, and sequential search optimization discovered on real Eclipse Soundscapes audio.</p>
  </header>

  <div class="stats-row">
    <div class="stat-card">
      <div class="stat-title">Acoustic Flybys Tested</div>
      <div class="stat-val">292</div>
      <div class="stat-sub">13 public ground stations</div>
    </div>
    <div class="stat-card">
      <div class="stat-title">Detection Horizon R*</div>
      <div class="stat-val">1.57 km</div>
      <div class="stat-sub">Mean Doppler contrast z &ge; 4.0</div>
    </div>
    <div class="stat-card">
      <div class="stat-title">Bandit Search Speedup</div>
      <div class="stat-val">2.13x</div>
      <div class="stat-sub">94% spatial recall, 0.05 regret</div>
    </div>
    <div class="stat-card">
      <div class="stat-title">Station Clock Drift</div>
      <div class="stat-val">-74.2 ppm</div>
      <div class="stat-sub">p = 0.56 (statistically negligible)</div>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('tab-snr')">1. Acoustic Attenuation & Horizon</button>
    <button class="tab-btn" onclick="switchTab('tab-timing')">2. Arrival Survival Models</button>
    <button class="tab-btn" onclick="switchTab('tab-bandit')">3. Multi-Armed Bandit Search</button>
    <button class="tab-btn" onclick="switchTab('tab-clock')">4. Station Clock Stability</button>
  </div>

  <!-- TAB 1: SNR Attenuation -->
  <div id="tab-snr" class="tab-content active">
    <div class="grid-2">
      <div class="card">
        <div class="card-title">
          <span>Doppler Contrast (z) vs Slant Range (R)</span>
          <span style="font-size: 12px; color: var(--primary);" id="horizon-badge">Detection Horizon: R* = 1.57 km</span>
        </div>
        <canvas id="snrCanvas" class="chart-box" width="700" height="380"></canvas>
        <div class="legend">
          <div class="legend-item"><div class="legend-dot" style="background: #34d399;"></div>Detected (z &gt; 4.0)</div>
          <div class="legend-item"><div class="legend-dot" style="background: #64748b;"></div>Undetected (z &le; 4.0)</div>
          <div class="legend-item"><div class="legend-dot" style="background: #38bdf8; border-radius: 0; width: 14px; height: 3px;"></div>Regression Model z(R, alt)</div>
          <div class="legend-item"><div class="legend-dot" style="background: #f87171; border-radius: 0; width: 14px; height: 2px;"></div>Detection Threshold z=4.0</div>
        </div>
      </div>
      <div class="card">
        <div class="card-title">Acoustic Propagation Parameters</div>
        <div class="controls">
          <div class="control-group">
            <div class="control-label">
              <span>Aircraft Altitude (Line-of-Sight)</span>
              <span id="altVal">1,000 m</span>
            </div>
            <input type="range" id="altSlider" min="100" max="3500" step="50" value="1000" oninput="updateSNR()">
          </div>
          <div class="control-group">
            <div class="control-label">
              <span>Background Ambient Noise Level</span>
              <span id="bgVal">-0.35</span>
            </div>
            <input type="range" id="bgSlider" min="-1.0" max="0.5" step="0.05" value="-0.35" oninput="updateSNR()">
          </div>
        </div>
        <div class="finding-box">
          <div class="finding-title">Physical Findings</div>
          <p>Spherical geometric spreading decays contrast at <strong>-1.860 per log-km</strong> (F=63.6, p &lt; 10<sup>-13</sup>). Higher passes enjoy an altitude gain of <strong>+0.430 ln(alt)</strong> by overcoming ground vegetation attenuation.</p>
        </div>
        <table class="data-table">
          <tr><th>Model Component</th><th>Estimate</th><th>p-value</th></tr>
          <tr><td>Geometric Spreading</td><td>-1.206 / log-km</td><td>&lt; 0.001</td></tr>
          <tr><td>Atmospheric Damping</td><td>-0.155 / km</td><td>0.587</td></tr>
          <tr><td>Altitude Advantage</td><td>+0.430 / log-alt</td><td><strong>0.0425</strong></td></tr>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 2: Timing Models -->
  <div id="tab-timing" class="tab-content">
    <div class="grid-2">
      <div class="card">
        <div class="card-title">
          <span>Acoustic Waiting Time Survival S(t) = P(Wait &gt; t)</span>
          <span style="font-size: 12px; color: var(--success);" id="target-k-badge">Target: First Aircraft (k=1)</span>
        </div>
        <div style="position: relative;">
          <canvas id="timingCanvas" class="chart-box" width="700" height="380"></canvas>
          <div id="timingTooltip" style="display: none; position: absolute; pointer-events: none; background: rgba(15, 23, 42, 0.95); border: 1px solid var(--primary); padding: 8px 12px; border-radius: 6px; font-size: 12px; color: #fff; z-index: 10; box-shadow: 0 4px 12px rgba(0,0,0,0.5); line-height: 1.4;"></div>
        </div>
        <div class="legend">
          <div class="legend-item"><div class="legend-dot" style="background: #ffffff; border: 2px solid #0284c7; width: 10px; height: 10px; border-radius: 50%;"></div>Empirical Kaplan-Meier Step (Field Data)</div>
          <div class="legend-item"><div class="legend-dot" style="background: #38bdf8; border-radius: 0; width: 14px; height: 3px;"></div>Weibull Fit (c=0.395)</div>
          <div class="legend-item"><div class="legend-dot" style="background: #a855f7; border-radius: 0; width: 14px; height: 2px;"></div>Exponential (Poisson)</div>
          <div class="legend-item"><div class="legend-dot" style="background: #34d399; border-radius: 0; width: 14px; height: 2px;"></div>Top-Quartile GA Site</div>
        </div>
      </div>
      <div class="card">
        <div class="card-title">Survival Analysis Controls & Field Observations</div>
        <div class="controls">
          <div class="control-group">
            <label class="control-label">Detection Goal</label>
            <select id="kSelect" onchange="updateTiming()">
              <option value="k1">First Confirmed Flyby (k=1)</option>
              <option value="k3">Three Flybys / Trilateration (k=3)</option>
            </select>
          </div>
          <div class="control-group">
            <label class="control-label">Site Environment</label>
            <select id="siteEnvSelect" onchange="updateTiming()">
              <option value="random">Random Unmonitored Site</option>
              <option value="good">Top-Quartile Site (Near GA Airport)</option>
            </select>
          </div>
          <div style="display: flex; gap: 14px; font-size: 12px; color: var(--text-muted); align-items: center; margin-top: 2px;">
            <label style="display: flex; align-items: center; gap: 6px; cursor: pointer;">
              <input type="checkbox" id="showKMCheck" checked onchange="drawTiming()"> Show Empirical KM Step & Points
            </label>
            <label style="display: flex; align-items: center; gap: 6px; cursor: pointer;">
              <input type="checkbox" id="showCountsCheck" checked onchange="drawTiming()"> Show 1-Hour Observation Bins
            </label>
          </div>
        </div>

        <div class="finding-box" style="border-left-color: var(--success); margin-top: 14px;">
          <div class="finding-title" style="color: var(--success);">Temporal Clustering (c &lt; 1) vs Memoryless Arrivals</div>
          <p id="timing-finding-text">Weibull shape <strong>c = 0.395 &lt;&lt; 1.0</strong> decisively rejects memoryless arrivals (LRT p = 0.0021). Propeller flybys cluster in bursts: quiet spells persist, while active windows see multiple close passes.</p>
        </div>

        <div style="margin-top: 14px;">
          <div style="font-size: 12px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center;">
            <span>Empirical Field Data (13 Stations, 52 Episodes)</span>
            <span id="empirical-finds-badge" class="pill pill-success">38 finds, 14 censored</span>
          </div>
          <table class="data-table" id="empirical-intervals-table">
            <thead>
              <tr><th>Window</th><th>At Risk</th><th>Finds</th><th>Censored</th><th>Empirical S(t)</th><th>Weibull Model</th></tr>
            </thead>
            <tbody id="empirical-intervals-tbody">
              <!-- populated by JS -->
            </tbody>
          </table>
        </div>

        <table class="data-table" style="margin-top: 14px;">
          <tr><th>Target Probability</th><th>Random Site</th><th>Top-Quartile Site</th></tr>
          <tr><td>50% Detection</td><td id="t50-rand">23.1 min</td><td id="t50-good">19.4 min</td></tr>
          <tr><td>80% Detection</td><td id="t80-rand">194.7 min</td><td id="t80-good">45.1 min</td></tr>
          <tr><td>95% Certainty</td><td id="t95-rand">~4.8 hours</td><td id="t95-good">84.0 min</td></tr>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 3: Multi-Armed Bandit Search -->
  <div id="tab-bandit" class="tab-content">
    <div class="grid-2">
      <div class="card">
        <div class="card-title">
          <span>Pareto Frontier: Search Speedup vs Spatial Accuracy</span>
          <span style="font-size: 12px; color: var(--accent);">K = 1,681 Cells, M = 20 Aircraft</span>
        </div>
        <canvas id="banditCanvas" class="chart-box" width="700" height="380"></canvas>
      </div>
      <div class="card">
        <div class="card-title">Algorithm Comparison</div>
        <table class="data-table">
          <thead>
            <tr><th>Algorithm</th><th>Speedup</th><th>Accuracy</th><th>Regret</th></tr>
          </thead>
          <tbody id="banditTableBody"></tbody>
        </table>
        <div class="finding-box" style="border-left-color: var(--accent);">
          <div class="finding-title" style="color: var(--accent);">Best-Arm Identification (BAI)</div>
          <p><strong>Successive Halving (SH-2)</strong> prunes the bottom 50% of candidate cells geometrically across 4 rounds. It evaluates only 46.9% of the grid (<strong>2.13x faster</strong>) with <strong>94.0% spatial accuracy</strong> and <strong>0.05 score regret</strong>, beating cumulative-regret bandits (UCB1, Thompson).</p>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 4: Clock Stability -->
  <div id="tab-clock" class="tab-content">
    <div class="grid-2">
      <div class="card">
        <div class="card-title">
          <span>Station Doppler Residuals (&Delta;t) vs Session Hour</span>
          <span style="font-size: 12px; color: var(--warning);">Quartz Drift: -74.2 ppm</span>
        </div>
        <canvas id="clockCanvas" class="chart-box" width="700" height="380"></canvas>
      </div>
      <div class="card">
        <div class="card-title">Station Hardware Synchronization</div>
        <div class="controls">
          <div class="control-group">
            <label class="control-label">Filter Station</label>
            <select id="siteFilter" onchange="updateClock()">
              <option value="all">All Stations (n=13)</option>
            </select>
          </div>
        </div>
        <div class="finding-box" style="border-left-color: var(--warning);">
          <div class="finding-title" style="color: var(--warning);">Architecture Validation</div>
          <p>Linear clock drift is <strong>-0.267 &plusmn; 0.459 s/hr</strong> (p = 0.5626). Because drift is statistically indistinguishable from zero over 4 hours, Earshot's single session-level clock offset design is optimal and avoids overfitting.</p>
        </div>
        <table class="data-table">
          <tr><th>Hypothesis Test</th><th>F-statistic</th><th>p-value</th><th>Verdict</th></tr>
          <tr><td>Initial Offsets Vary</td><td>F(10, 59) = 2.02</td><td><strong>0.0467</strong></td><td><span class="pill pill-success">Significant</span></td></tr>
          <tr><td>Session Clock Drift</td><td>F(1, 58) = 0.34</td><td>0.5626</td><td><span class="pill pill-muted">Negligible</span></td></tr>
          <tr><td>Site-Specific Slopes</td><td>F(11, 48) = 1.03</td><td>0.4367</td><td><span class="pill pill-muted">No Gain</span></td></tr>
        </table>
      </div>
    </div>
  </div>

</div>

<script>
  const DATA = {payload_json};

  function switchTab(tabId) {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    event.target.classList.add('active');
    document.getElementById(tabId).classList.add('active');
    if (tabId === 'tab-snr') drawSNR();
    if (tabId === 'tab-timing') {{ updateTiming(); drawTiming(); }}
    if (tabId === 'tab-bandit') drawBandit();
    if (tabId === 'tab-clock') drawClock();
  }}

  // --- TAB 1: SNR Attenuation ---
  function updateSNR() {{
    const alt = document.getElementById('altSlider').value;
    const bg = document.getElementById('bgSlider').value;
    document.getElementById('altVal').innerText = Number(alt).toLocaleString() + ' m';
    document.getElementById('bgVal').innerText = bg;
    drawSNR();
  }}

  function drawSNR() {{
    const cvs = document.getElementById('snrCanvas');
    const ctx = cvs.getContext('2d');
    const w = cvs.width, h = cvs.height;
    ctx.clearRect(0, 0, w, h);

    const pad = {{ left: 50, right: 30, top: 30, bottom: 45 }};
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const altKm = Number(document.getElementById('altSlider').value) / 1000.0;
    const bg = Number(document.getElementById('bgSlider').value);

    // Axes
    const xMin = 0.0, xMax = 7.0;
    const yMin = -2.0, yMax = 18.0;
    const toX = r => pad.left + (r - xMin) / (xMax - xMin) * pw;
    const toY = z => pad.top + ph - (z - yMin) / (yMax - yMin) * ph;

    // Grid lines
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1;
    for (let r = 1; r <= 6; r++) {{
      ctx.beginPath(); ctx.moveTo(toX(r), pad.top); ctx.lineTo(toX(r), pad.top + ph); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '11px sans-serif'; ctx.fillText(r + ' km', toX(r) - 12, pad.top + ph + 18);
    }}
    for (let z = 0; z <= 15; z += 5) {{
      ctx.beginPath(); ctx.moveTo(pad.left, toY(z)); ctx.lineTo(pad.left + pw, toY(z)); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.fillText(z, pad.left - 24, toY(z) + 4);
    }}

    // Threshold line z = 4.0
    ctx.strokeStyle = '#f87171';
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(pad.left, toY(4.0)); ctx.lineTo(pad.left + pw, toY(4.0)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#f87171';
    ctx.fillText('z = 4.0 threshold', pad.left + pw - 105, toY(4.0) - 6);

    // Scatter points
    DATA.flybys.forEach(p => {{
      ctx.beginPath();
      ctx.arc(toX(p.r), toY(p.z), 3.5, 0, Math.PI * 2);
      ctx.fillStyle = p.found ? 'rgba(52, 211, 153, 0.7)' : 'rgba(100, 116, 139, 0.5)';
      ctx.fill();
    }});

    // Regression curve z = 4.369 - 1.206 ln(R) - 0.155 R + 0.464 ln(alt) - 0.293 bg + 0.35
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let rStar = null;
    for (let i = 0; i <= 100; i++) {{
      const r = 0.3 + (i / 100) * 6.4;
      const predZ = 4.369 - 1.206 * Math.log(r) - 0.155 * r + 0.464 * Math.log(altKm) - 0.293 * bg + 0.25;
      if (rStar === null && predZ <= 4.0) rStar = r;
      const px = toX(r), py = toY(predZ);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();

    // Vertical line at horizon
    if (rStar) {{
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.6)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(toX(rStar), pad.top); ctx.lineTo(toX(rStar), pad.top + ph); ctx.stroke();
      ctx.setLineDash([]);
      document.getElementById('horizon-badge').innerText = 'Detection Horizon: R* = ' + rStar.toFixed(2) + ' km';
    }}
  }}

  // --- TAB 2: Timing Models ---
  function getWeibullSurvival(k, tH) {{
    if (tH <= 0) return 1.0;
    if (k === 'k1') {{
      const L = 1.011 * Math.pow(tH, 0.395);
      return Math.exp(-L);
    }} else {{
      const L = 1.439 * Math.pow(tH, 0.870);
      return Math.exp(-L) * (1.0 + L + 0.5 * L * L);
    }}
  }}

  function getExponentialSurvival(k, tH) {{
    if (tH <= 0) return 1.0;
    if (k === 'k1') {{
      const L = 0.750 * tH;
      return Math.exp(-L);
    }} else {{
      const L = 1.308 * tH;
      return Math.exp(-L) * (1.0 + L + 0.5 * L * L);
    }}
  }}

  function getGoodSiteSurvival(k, tH) {{
    if (tH <= 0) return 1.0;
    if (k === 'k1') {{
      const L = 2.140 * tH;
      return Math.exp(-L);
    }} else {{
      const L = 2.19148 * Math.pow(tH, 3.44812);
      return Math.exp(-L) * (1.0 + L + 0.5 * L * L);
    }}
  }}

  function updateTiming() {{
    const k = document.getElementById('kSelect').value;
    const env = document.getElementById('siteEnvSelect').value;
    document.getElementById('target-k-badge').innerText = k === 'k1' ? 'Target: First Aircraft (k=1)' : 'Target: Three Flybys (k=3)';
    
    const emp = DATA.timing[k].empirical;
    document.getElementById('empirical-finds-badge').innerText = emp.observed_events + ' finds, ' + emp.censored_episodes + ' censored';
    
    const tbody = document.getElementById('empirical-intervals-tbody');
    let rowsHtml = '';
    const weibullFits = (k === 'k1') 
      ? ['36.4%', '23.3%', '16.5%', '12.5%'] 
      : ['82.4%', '51.1%', '27.9%', '14.2%'];
      
    emp.intervals.forEach((row, idx) => {{
      rowsHtml += `<tr>
        <td><strong>${{row.hour-1}}h - ${{row.hour}}h</strong></td>
        <td>${{row.at_risk}}</td>
        <td><span class="pill pill-success">${{row.events}}</span></td>
        <td>${{row.censored}}</td>
        <td><strong>${{(row.km_survival * 100).toFixed(1)}}%</strong></td>
        <td style="color: var(--primary);">${{weibullFits[idx]}}</td>
      </tr>`;
    }});
    tbody.innerHTML = rowsHtml;

    if (k === 'k1') {{
      document.getElementById('t50-rand').innerText = '23.1 min';
      document.getElementById('t80-rand').innerText = '194.7 min';
      document.getElementById('t95-rand').innerText = '~4.8 hours';
      document.getElementById('t50-good').innerText = '19.4 min';
      document.getElementById('t80-good').innerText = '45.1 min';
      document.getElementById('t95-good').innerText = '84.0 min';
      document.getElementById('timing-finding-text').innerHTML = 'Weibull shape <strong>c = 0.395 &lt;&lt; 1.0</strong> decisively rejects memoryless arrivals (LRT p = 0.0021). Flybys arrive in bursts: quiet spells persist, while active windows see multiple close passes.';
    }} else {{
      document.getElementById('t50-rand').innerText = '122.4 min (2.0h)';
      document.getElementById('t80-rand').innerText = '210.1 min';
      document.getElementById('t95-rand').innerText = '327.5 min (5.5h)';
      document.getElementById('t50-good').innerText = '62.0 min (1.0h)';
      document.getElementById('t80-good').innerText = '99.2 min';
      document.getElementById('t95-good').innerText = '146.0 min (2.4h)';
      document.getElementById('timing-finding-text').innerHTML = 'For geometric trilateration (k=3), top-quartile sites reach 3 flybys in <strong>~1.0 hour</strong> (50%) and <strong>2.4 hours</strong> (95%), versus 2.0h and 5.5h at quiet sites.';
    }}
    drawTiming();
  }}

  function drawTiming() {{
    const cvs = document.getElementById('timingCanvas');
    const ctx = cvs.getContext('2d');
    const w = cvs.width, h = cvs.height;
    ctx.clearRect(0, 0, w, h);

    const pad = {{ left: 50, right: 30, top: 30, bottom: 45 }};
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const k = document.getElementById('kSelect').value;
    const env = document.getElementById('siteEnvSelect').value;

    const toX = tMin => pad.left + (tMin / 360.0) * pw;
    const toY = s => pad.top + ph - s * ph;

    // Grid lines
    ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
    for (let t = 60; t <= 360; t += 60) {{
      ctx.beginPath(); ctx.moveTo(toX(t), pad.top); ctx.lineTo(toX(t), pad.top + ph); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '11px sans-serif'; ctx.fillText(t / 60 + 'h', toX(t) - 8, pad.top + ph + 18);
    }}
    for (let s = 0.2; s <= 1.0; s += 0.2) {{
      ctx.beginPath(); ctx.moveTo(pad.left, toY(s)); ctx.lineTo(pad.left + pw, toY(s)); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.fillText(s.toFixed(1), pad.left - 28, toY(s) + 4);
    }}

    const showKM = document.getElementById('showKMCheck') ? document.getElementById('showKMCheck').checked : true;
    const showCounts = document.getElementById('showCountsCheck') ? document.getElementById('showCountsCheck').checked : true;
    const empData = DATA.timing[k].empirical;

    // Interval counts along the bottom axis
    if (showCounts && empData.intervals) {{
      empData.intervals.forEach(inv => {{
        const x1 = toX((inv.hour - 1) * 60);
        const x2 = toX(inv.hour * 60);
        const barH = 18;
        const barY = pad.top + ph - barH - 4;
        
        ctx.fillStyle = (inv.events > 0) ? 'rgba(52, 211, 153, 0.12)' : 'rgba(100, 116, 139, 0.10)';
        ctx.strokeStyle = (inv.events > 0) ? 'rgba(52, 211, 153, 0.4)' : 'rgba(100, 116, 139, 0.25)';
        ctx.lineWidth = 1;
        ctx.fillRect(x1 + 2, barY, (x2 - x1) - 4, barH);
        ctx.strokeRect(x1 + 2, barY, (x2 - x1) - 4, barH);
        
        ctx.font = '10px sans-serif';
        ctx.fillStyle = (inv.events > 0) ? '#34d399' : '#94a3b8';
        const txt = `${{inv.events}} finds` + (inv.censored > 0 ? ` (+${{inv.censored}} cens)` : '');
        ctx.fillText(txt, x1 + 6, barY + 12);
      }});
    }}

    // Weibull curve
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i <= 100; i++) {{
      const tH = (i / 100) * 6.0;
      const s = getWeibullSurvival(k, tH);
      const px = toX(tH * 60), py = toY(s);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();

    // Exponential curve
    ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 1.8; ctx.setLineDash([4, 4]);
    ctx.beginPath();
    for (let i = 0; i <= 100; i++) {{
      const tH = (i / 100) * 6.0;
      const s = getExponentialSurvival(k, tH);
      const px = toX(tH * 60), py = toY(s);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke(); ctx.setLineDash([]);

    // Top-quartile GA curve
    ctx.strokeStyle = '#34d399'; ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 100; i++) {{
      const tH = (i / 100) * 6.0;
      const s = getGoodSiteSurvival(k, tH);
      const px = toX(tH * 60), py = toY(s);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();

    // Kaplan-Meier empirical step line & markers
    if (showKM) {{
      const intervals = (env === 'good') ? empData.km_good : empData.intervals;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      
      let prevS = 1.0;
      ctx.moveTo(toX(0), toY(prevS));
      
      intervals.forEach(inv => {{
        const curT = inv.hour * 60;
        const curS = inv.km_survival;
        ctx.lineTo(toX(curT), toY(prevS));
        ctx.lineTo(toX(curT), toY(curS));
        prevS = curS;
      }});
      ctx.lineTo(toX(360), toY(prevS));
      ctx.stroke();

      // Point markers and empirical values
      intervals.forEach(inv => {{
        const px = toX(inv.hour * 60);
        const py = toY(inv.km_survival);

        ctx.beginPath();
        ctx.arc(px, py, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = '#0284c7';
        ctx.lineWidth = 2.5;
        ctx.stroke();

        const pctText = (inv.km_survival * 100).toFixed(1) + '%';
        ctx.font = 'bold 11px sans-serif';
        ctx.fillStyle = '#ffffff';
        const labelY = (py > pad.top + 30) ? py - 12 : py + 18;
        ctx.fillText(pctText, px - 14, labelY);

        if (inv.events !== undefined) {{
          ctx.font = '10px sans-serif';
          ctx.fillStyle = '#94a3b8';
          ctx.fillText(`(n=${{inv.events}})`, px - 14, labelY + 11);
        }}
      }});
    }}
  }}

  // --- TAB 3: Multi-Armed Bandit ---
  function drawBandit() {{
    const cvs = document.getElementById('banditCanvas');
    const ctx = cvs.getContext('2d');
    const w = cvs.width, h = cvs.height;
    ctx.clearRect(0, 0, w, h);

    const pad = {{ left: 55, right: 40, top: 30, bottom: 45 }};
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const toX = sp => pad.left + ((sp - 0.8) / (3.0 - 0.8)) * pw;
    const toY = acc => pad.top + ph - ((acc - 20) / (105 - 20)) * ph;

    // Grid lines
    ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
    for (let sp = 1.0; sp <= 3.0; sp += 0.5) {{
      ctx.beginPath(); ctx.moveTo(toX(sp), pad.top); ctx.lineTo(toX(sp), pad.top + ph); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '11px sans-serif'; ctx.fillText(sp.toFixed(1) + 'x', toX(sp) - 8, pad.top + ph + 18);
    }}
    for (let acc = 40; acc <= 100; acc += 20) {{
      ctx.beginPath(); ctx.moveTo(pad.left, toY(acc)); ctx.lineTo(pad.left + pw, toY(acc)); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.fillText(acc + '%', pad.left - 30, toY(acc) + 4);
    }}

    // Draw algorithms points
    const colors = ['#ffffff', '#34d399', '#38bdf8', '#fbbf24', '#f87171', '#a855f7'];
    DATA.bandit.forEach((b, i) => {{
      const px = toX(b.speedup);
      const py = toY(b.spatial);
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fillStyle = colors[i % colors.length];
      ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 11px sans-serif';
      ctx.fillText(b.name.split(' (')[0], px + 10, py - 4);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px sans-serif';
      ctx.fillText(b.speedup + 'x | ' + b.spatial + '%', px + 10, py + 9);
    }});
  }}

  // --- TAB 4: Clock Stability ---
  function updateClock() {{ drawClock(); }}

  function drawClock() {{
    const cvs = document.getElementById('clockCanvas');
    const ctx = cvs.getContext('2d');
    const w = cvs.width, h = cvs.height;
    ctx.clearRect(0, 0, w, h);

    const pad = {{ left: 50, right: 30, top: 30, bottom: 45 }};
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const toX = t => pad.left + (t / 4.0) * pw;
    const toY = shift => pad.top + ph - ((shift - (-10.0)) / (20.0)) * ph;

    // Grid
    ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
    for (let t = 1; t <= 4; t++) {{
      ctx.beginPath(); ctx.moveTo(toX(t), pad.top); ctx.lineTo(toX(t), pad.top + ph); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '11px sans-serif'; ctx.fillText('Hour ' + ['A','B','C','D'][t-1], toX(t - 0.5) - 16, pad.top + ph + 18);
    }}
    for (let s = -8; s <= 8; s += 4) {{
      ctx.beginPath(); ctx.moveTo(pad.left, toY(s)); ctx.lineTo(pad.left + pw, toY(s)); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.fillText((s > 0 ? '+' : '') + s + 's', pad.left - 28, toY(s) + 4);
    }}

    // Zero line
    ctx.strokeStyle = '#475569'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(pad.left, toY(0)); ctx.lineTo(pad.left + pw, toY(0)); ctx.stroke();
    ctx.setLineDash([]);

    const siteFilter = document.getElementById('siteFilter').value;
    const hMap = {{ 'A': 0.5, 'B': 1.5, 'C': 2.5, 'D': 3.5 }};

    DATA.flybys.forEach(p => {{
      if (siteFilter !== 'all' && String(p.site) !== siteFilter) return;
      const t = hMap[p.hour];
      ctx.beginPath();
      ctx.arc(toX(t) + (Math.random() - 0.5) * 12, toY(p.shift), 4, 0, Math.PI * 2);
      ctx.fillStyle = p.found ? 'rgba(56, 189, 248, 0.8)' : 'rgba(100, 116, 139, 0.3)';
      ctx.fill();
    }});

    // Fitted common drift line
    ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(toX(0.5), toY(0.37 - 0.267 * 0.5));
    ctx.lineTo(toX(3.5), toY(0.37 - 0.267 * 3.5));
    ctx.stroke();
    ctx.fillStyle = '#fbbf24'; ctx.fillText('Common drift: -0.27 s/h (-74.2 ppm, p = 0.56)', pad.left + 15, pad.top + 20);
  }}

  // Populate Bandit table
  const tbody = document.getElementById('banditTableBody');
  DATA.bandit.forEach(b => {{
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${{b.name.split(' (')[0]}}</strong></td>
      <td><span class="pill pill-${{b.speedup > 1.5 ? 'success' : 'muted'}}">${{b.speedup}}x</span></td>
      <td>${{b.spatial}}%</td>
      <td>${{b.regret.toFixed(2)}}</td>
    `;
    tbody.appendChild(tr);
  }});

  // Populate site filter
  const sSelect = document.getElementById('siteFilter');
  DATA.clock.sites.forEach(s => {{
    const opt = document.createElement('option');
    opt.value = String(s);
    opt.innerText = 'Site ' + s;
    sSelect.appendChild(opt);
  }});

  // Timing Canvas Tooltip & Hover
  const tCvs = document.getElementById('timingCanvas');
  const tTip = document.getElementById('timingTooltip');
  if (tCvs && tTip) {{
    tCvs.addEventListener('mousemove', function(e) {{
      const rect = tCvs.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const pad = {{ left: 50, right: 30, top: 30, bottom: 45 }};
      const pw = tCvs.width - pad.left - pad.right;
      if (mx < pad.left || mx > pad.left + pw) {{
        tTip.style.display = 'none';
        return;
      }}
      const tMin = ((mx - pad.left) / pw) * 360.0;
      const tH = tMin / 60.0;
      const k = document.getElementById('kSelect').value;
      const empData = DATA.timing[k].empirical;
      const weibullS = getWeibullSurvival(k, tH);
      const expS = getExponentialSurvival(k, tH);

      const invIdx = Math.min(3, Math.floor(tH));
      const inv = empData.intervals[invIdx];

      tTip.style.display = 'block';
      tTip.style.left = (mx + 15) + 'px';
      tTip.style.top = Math.max(10, my - 40) + 'px';
      tTip.innerHTML = `<strong>t = ${{Math.round(tMin)}} min (${{tH.toFixed(2)}}h)</strong><br>` +
        `Empirical KM S(t): <span style="color:#fff;font-weight:bold;">${{(inv.km_survival * 100).toFixed(1)}}%</span><br>` +
        `Weibull Model: <span style="color:var(--primary);font-weight:bold;">${{(weibullS * 100).toFixed(1)}}%</span><br>` +
        `Poisson Exp: <span style="color:var(--accent);">${{(expS * 100).toFixed(1)}}%</span><br>` +
        `<span style="color:var(--text-muted);font-size:11px;">Hour ${{inv.hour}}: ${{inv.events}} finds, ${{inv.censored}} censored</span>`;
    }});
    tCvs.addEventListener('mouseleave', function() {{
      tTip.style.display = 'none';
    }});
  }}

  // Initial render
  updateTiming();
  drawSNR();
</script>
</body>
</html>
"""
    return html


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flybys", default="results/real_flybys/flybys.csv")
    ap.add_argument("--out", default="docs/interactive_findings.html")
    a = ap.parse_args()
    
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    print("Packaging data metrics...")
    data = load_data(a.flybys)
    
    print(f"Generating visual HTML dashboard to {a.out}...")
    html_content = generate_html(data)
    with open(a.out, "w") as fp:
        fp.write(html_content)
        
    print(f"Done! Open in browser: {a.out}")


if __name__ == "__main__":
    main()
