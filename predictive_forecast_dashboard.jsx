import React, { useState, useMemo } from "react";
import {
  ComposedChart, Line, Area, BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine, Legend,
} from "recharts";
import { TrendingUp, Target, Activity, Gauge, Info } from "lucide-react";

/* ---------------------------------------------------------------------- */
/*  Embedded pipeline output (pandas -> feature engineering -> sklearn)    */
/* ---------------------------------------------------------------------- */
const RESULTS = {"target":"revenue","best_model":"Linear Regression","holdout_months":6,"forecast_horizon":6,"model_comparison":[{"model":"Seasonal naive","mae":22915.4,"rmse":27249.2,"mape":17.45,"r2":-15.939},{"model":"Linear Regression","mae":4909.2,"rmse":5352.2,"mape":3.82,"r2":0.347},{"model":"Random Forest","mae":9929.1,"rmse":13070.2,"mape":7.68,"r2":-2.897},{"model":"Gradient Boosting","mae":11788.1,"rmse":16336.9,"mape":8.97,"r2":-5.089}],"historical":[{"date":"2022-06-01","actual":96005.0},{"date":"2022-07-01","actual":96501.0},{"date":"2022-08-01","actual":90093.0},{"date":"2022-09-01","actual":81625.0},{"date":"2022-10-01","actual":77578.0},{"date":"2022-11-01","actual":80320.0},{"date":"2022-12-01","actual":83984.0},{"date":"2023-01-01","actual":83358.0},{"date":"2023-02-01","actual":81908.0},{"date":"2023-03-01","actual":89492.0},{"date":"2023-04-01","actual":102277.0},{"date":"2023-05-01","actual":107965.0},{"date":"2023-06-01","actual":109906.0},{"date":"2023-07-01","actual":104802.0},{"date":"2023-08-01","actual":104584.0},{"date":"2023-09-01","actual":101750.0},{"date":"2023-10-01","actual":87306.0},{"date":"2023-11-01","actual":96027.0},{"date":"2023-12-01","actual":89210.0},{"date":"2024-01-01","actual":85777.0},{"date":"2024-02-01","actual":89704.0},{"date":"2024-03-01","actual":104574.0},{"date":"2024-04-01","actual":108360.0},{"date":"2024-05-01","actual":121069.0},{"date":"2024-06-01","actual":191557.0},{"date":"2024-07-01","actual":121388.0},{"date":"2024-08-01","actual":107600.0},{"date":"2024-09-01","actual":110030.0},{"date":"2024-10-01","actual":106211.0},{"date":"2024-11-01","actual":111888.0},{"date":"2024-12-01","actual":104232.0},{"date":"2025-01-01","actual":105512.0},{"date":"2025-02-01","actual":106793.0},{"date":"2025-03-01","actual":119197.0},{"date":"2025-04-01","actual":131602.0},{"date":"2025-05-01","actual":130001.0},{"date":"2025-06-01","actual":136254.0},{"date":"2025-07-01","actual":139351.0},{"date":"2025-08-01","actual":129183.0},{"date":"2025-09-01","actual":125287.0},{"date":"2025-10-01","actual":120342.0},{"date":"2025-11-01","actual":125144.0}],"backtest":[{"date":"2025-06-01","actual":136254.0,"predicted":141969.0},{"date":"2025-07-01","actual":139351.0,"predicted":141258.0},{"date":"2025-08-01","actual":129183.0,"predicted":136711.0},{"date":"2025-09-01","actual":125287.0,"predicted":129872.0},{"date":"2025-10-01","actual":120342.0,"predicted":122896.0},{"date":"2025-11-01","actual":125144.0,"predicted":117977.0}],"forecast":[{"date":"2025-12-01","forecast":116370.0,"lower":110327.0,"upper":122414.0},{"date":"2026-01-01","forecast":119586.0,"lower":111039.0,"upper":128133.0},{"date":"2026-02-01","forecast":126400.0,"lower":115932.0,"upper":136868.0},{"date":"2026-03-01","forecast":135300.0,"lower":123213.0,"upper":147387.0},{"date":"2026-04-01","forecast":144215.0,"lower":130701.0,"upper":157729.0},{"date":"2026-05-01","forecast":151070.0,"lower":136266.0,"upper":165874.0}],"feature_importance":[{"feature":"month_cos","importance":0.9265},{"feature":"t","importance":0.0701},{"feature":"month_sin","importance":0.0034}],"residual_std":4721.5};

/* ---------------------------------------------------------------------- */
/*  Design tokens                                                          */
/* ---------------------------------------------------------------------- */
const T = {
  void: "#0A0E14",
  panel: "#121722",
  panel2: "#171D2A",
  line: "#232A3A",
  lineSoft: "#1B2130",
  paper: "#E8ECF3",
  dim: "#8892A8",
  faint: "#545C74",
  mint: "#4FD1A5",
  sky: "#6EA8FE",
  amber: "#F5B942",
  coral: "#F2665A",
};

const FEATURE_LABELS = {
  t: "Overall trend",
  month_sin: "Seasonality (time of year)",
  month_cos: "Seasonality (time of year)",
  lag_1: "Last month's value",
  lag_3: "Value 3 months ago",
  lag_12: "Same month, last year",
  roll_mean_3: "3-month rolling average",
};

const monthLabel = (dateStr) => {
  const d = new Date(dateStr + "T00:00:00");
  return d.toLocaleDateString("en-US", { month: "short", year: "2-digit" });
};

const fmtCurrency = (n) => "$" + Math.round(n).toLocaleString("en-US");
const fmtCurrencyFull = (n) => "$" + Math.round(n).toLocaleString("en-US");

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) return null;
  const p = {};
  payload.forEach((item) => { p[item.dataKey] = item.value; });
  return (
    <div className="fc-tooltip">
      <div className="fc-tooltip-label">{label}</div>
      {p.actual != null && <div className="fc-tooltip-row"><span className="fc-dot" style={{ background: T.mint }} />Actual<span className="fc-val">{fmtCurrency(p.actual)}</span></div>}
      {p.predicted != null && <div className="fc-tooltip-row"><span className="fc-dot" style={{ background: T.sky }} />Backtest prediction<span className="fc-val">{fmtCurrency(p.predicted)}</span></div>}
      {p.forecast != null && <div className="fc-tooltip-row"><span className="fc-dot" style={{ background: T.amber }} />Forecast<span className="fc-val">{fmtCurrency(p.forecast)}</span></div>}
      {p.upper != null && <div className="fc-tooltip-row"><span className="fc-dot" style={{ background: T.amber, opacity: 0.4 }} />Range<span className="fc-val">{fmtCurrency(p.lower)}–{fmtCurrency(p.upper)}</span></div>}
    </div>
  );
}

function BarTooltip({ active, payload, label, fmt }) {
  if (!active || !payload || !payload.length) return null;
  return (
    <div className="fc-tooltip">
      <div className="fc-tooltip-label">{label}</div>
      <div className="fc-tooltip-row"><span className="fc-val">{fmt ? fmt(payload[0].value) : payload[0].value}</span></div>
    </div>
  );
}

export default function PredictiveForecastDashboard() {
  const [view, setView] = useState("chart"); // chart | table

  const bestModel = RESULTS.best_model;
  const bestMetrics = RESULTS.model_comparison.find((m) => m.model === bestModel);

  const chartData = useMemo(() => {
    const backtestByDate = Object.fromEntries(RESULTS.backtest.map((b) => [b.date, b.predicted]));
    const rows = RESULTS.historical.map((h) => ({
      date: h.date,
      label: monthLabel(h.date),
      actual: h.actual,
      predicted: backtestByDate[h.date] !== undefined ? backtestByDate[h.date] : null,
    }));
    // bridge the historical/forecast lines so the dashed forecast + cone start exactly at "today"
    const last = rows[rows.length - 1];
    last.forecast = last.actual;
    last.lower = last.actual;
    last.upper = last.actual;
    last.bandWidth = 0;

    RESULTS.forecast.forEach((f) => {
      rows.push({
        date: f.date,
        label: monthLabel(f.date),
        actual: null,
        predicted: null,
        forecast: f.forecast,
        lower: f.lower,
        upper: f.upper,
        bandWidth: Math.round(f.upper - f.lower),
      });
    });
    return rows;
  }, []);

  const todayLabel = monthLabel(RESULTS.historical[RESULTS.historical.length - 1].date);

  const modelBarData = useMemo(
    () => [...RESULTS.model_comparison].sort((a, b) => a.mae - b.mae),
    []
  );

  const driverData = useMemo(() => {
    const merged = {};
    RESULTS.feature_importance.forEach((f) => {
      const label = FEATURE_LABELS[f.feature] || f.feature;
      merged[label] = (merged[label] || 0) + f.importance;
    });
    return Object.entries(merged)
      .map(([name, value]) => ({ name, value: Math.round(value * 1000) / 1000 }))
      .sort((a, b) => b.value - a.value);
  }, []);

  const residuals = useMemo(
    () => RESULTS.backtest.map((b) => ({
      label: monthLabel(b.date),
      residual: Math.round(b.actual - b.predicted),
      actual: b.actual,
      predicted: b.predicted,
    })),
    []
  );
  const maxAbsResidual = Math.max(1, ...residuals.map((r) => Math.abs(r.residual)));

  return (
    <div className="fc-root">
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@600;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

        .fc-root {
          --void: ${T.void}; --panel: ${T.panel}; --panel2: ${T.panel2};
          --line: ${T.line}; --lineSoft: ${T.lineSoft};
          --paper: ${T.paper}; --dim: ${T.dim}; --faint: ${T.faint};
          --mint: ${T.mint}; --sky: ${T.sky}; --amber: ${T.amber}; --coral: ${T.coral};
          background: var(--void);
          color: var(--paper);
          font-family: 'IBM Plex Sans', sans-serif;
          border-radius: 14px;
          padding: 22px;
          box-sizing: border-box;
          width: 100%;
        }
        .fc-root * { box-sizing: border-box; }
        .fc-mono { font-family: 'IBM Plex Mono', monospace; }

        .fc-header { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; padding-bottom: 16px; border-bottom: 1px solid var(--line); }
        .fc-title { font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 21px; margin: 0; letter-spacing: -0.01em; }
        .fc-subtitle { font-size: 12px; color: var(--dim); margin-top: 5px; font-family: 'IBM Plex Mono', monospace; }
        .fc-model-badge { display: inline-flex; align-items: center; gap: 6px; background: rgba(79,209,165,0.1); border: 1px solid #2E7C60; color: var(--mint); font-size: 11.5px; padding: 6px 12px; border-radius: 999px; font-family: 'IBM Plex Mono', monospace; }

        .fc-kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; margin-bottom: 14px; }
        .fc-kpi { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
        .fc-kpi-label { font-size: 10.5px; letter-spacing: 0.07em; text-transform: uppercase; color: var(--faint); font-family: 'IBM Plex Mono', monospace; display: flex; align-items: center; gap: 5px; margin-bottom: 8px; }
        .fc-kpi-value { font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 23px; color: var(--paper); }
        .fc-kpi-note { font-size: 11px; color: var(--dim); margin-top: 4px; }

        .fc-panel { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 18px; margin-bottom: 12px; }
        .fc-panel-head { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px; flex-wrap: wrap; gap: 10px; }
        .fc-eyebrow { font-size: 10px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--faint); font-family: 'IBM Plex Mono', monospace; margin-bottom: 3px; }
        .fc-panel-title { font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 15px; }
        .fc-panel-note { font-size: 11px; color: var(--dim); max-width: 320px; text-align: right; line-height: 1.5; }

        .fc-legend-row { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 10px; }
        .fc-legend-item { display: flex; align-items: center; gap: 6px; font-size: 11.5px; color: var(--dim); }
        .fc-legend-swatch { width: 14px; height: 3px; border-radius: 2px; }
        .fc-legend-dashed { background: repeating-linear-gradient(90deg, currentColor 0 4px, transparent 4px 7px); height: 2px; }

        .fc-tooltip { background: #05070C; border: 1px solid var(--line); border-radius: 8px; padding: 9px 11px; font-size: 11.5px; min-width: 170px; }
        .fc-tooltip-label { font-family: 'IBM Plex Mono'; color: var(--dim); margin-bottom: 6px; }
        .fc-tooltip-row { display: flex; align-items: center; gap: 6px; padding: 2px 0; }
        .fc-dot { width: 7px; height: 7px; border-radius: 2px; flex-shrink: 0; }
        .fc-val { margin-left: auto; font-family: 'IBM Plex Mono'; color: var(--paper); font-weight: 500; }

        .fc-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }

        .fc-toggle-group { display: flex; border: 1px solid var(--line); border-radius: 7px; overflow: hidden; }
        .fc-toggle-btn { background: var(--panel2); color: var(--dim); border: none; font-size: 11px; padding: 6px 11px; cursor: pointer; font-family: 'IBM Plex Sans'; }
        .fc-toggle-btn.active { background: rgba(245,185,66,0.15); color: var(--amber); }

        .fc-driver-list { display: flex; flex-direction: column; gap: 10px; }
        .fc-driver-row { display: grid; grid-template-columns: 150px 1fr 46px; align-items: center; gap: 10px; }
        .fc-driver-name { font-size: 12px; color: var(--dim); }
        .fc-driver-track { height: 8px; background: var(--panel2); border-radius: 4px; overflow: hidden; }
        .fc-driver-fill { height: 100%; background: var(--sky); border-radius: 4px; }
        .fc-driver-val { font-family: 'IBM Plex Mono'; font-size: 11.5px; color: var(--paper); text-align: right; }

        .fc-resid-list { display: flex; flex-direction: column; gap: 7px; }
        .fc-resid-row { display: grid; grid-template-columns: 56px 1fr 70px; align-items: center; gap: 10px; }
        .fc-resid-label { font-size: 11px; color: var(--dim); font-family: 'IBM Plex Mono'; }
        .fc-resid-track { position: relative; height: 8px; background: var(--panel2); border-radius: 4px; }
        .fc-resid-center { position: absolute; left: 50%; top: -3px; bottom: -3px; width: 1px; background: var(--faint); }
        .fc-resid-fill { position: absolute; top: 0; bottom: 0; border-radius: 3px; }
        .fc-resid-val { font-family: 'IBM Plex Mono'; font-size: 11px; text-align: right; }

        table.fc-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
        .fc-table th { text-align: left; font-size: 10.5px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--faint); font-family: 'IBM Plex Mono'; padding: 8px 10px; border-bottom: 1px solid var(--line); }
        .fc-table td { padding: 9px 10px; border-bottom: 1px solid var(--lineSoft); color: var(--paper); }
        .fc-table tr:last-child td { border-bottom: none; }
        .fc-num { font-family: 'IBM Plex Mono'; text-align: right; }

        .fc-methodology { font-size: 11.5px; color: var(--dim); line-height: 1.65; }
        .fc-methodology b { color: var(--paper); font-weight: 500; }
        .fc-methodology ul { margin: 8px 0 0; padding-left: 18px; }
        .fc-methodology li { margin-bottom: 5px; }

        .fc-footer { margin-top: 4px; font-size: 11px; color: var(--faint); text-align: center; }

        @media (max-width: 820px) {
          .fc-kpi-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
          .fc-grid-2 { grid-template-columns: 1fr; }
        }
        @media (max-width: 480px) {
          .fc-kpi-grid { grid-template-columns: 1fr; }
        }
      `}</style>

      <div className="fc-header">
        <div>
          <h1 className="fc-title">Signal Forecast — revenue prediction</h1>
          <div className="fc-subtitle">REGRESSION + TIME-SERIES · {RESULTS.forecast_horizon}-MONTH FORECAST · BACKTESTED ON LAST {RESULTS.holdout_months} MONTHS</div>
        </div>
        <span className="fc-model-badge"><Target size={13} /> Best model: {bestModel}</span>
      </div>

      {/* KPIs */}
      <div className="fc-kpi-grid">
        <div className="fc-kpi">
          <div className="fc-kpi-label"><Gauge size={12} /> MAE</div>
          <div className="fc-kpi-value">{fmtCurrency(bestMetrics.mae)}</div>
          <div className="fc-kpi-note">Average miss per month</div>
        </div>
        <div className="fc-kpi">
          <div className="fc-kpi-label"><Activity size={12} /> RMSE</div>
          <div className="fc-kpi-value">{fmtCurrency(bestMetrics.rmse)}</div>
          <div className="fc-kpi-note">Penalizes larger misses</div>
        </div>
        <div className="fc-kpi">
          <div className="fc-kpi-label"><TrendingUp size={12} /> MAPE</div>
          <div className="fc-kpi-value">{bestMetrics.mape}%</div>
          <div className="fc-kpi-note">Typical percentage error</div>
        </div>
        <div className="fc-kpi">
          <div className="fc-kpi-label"><Info size={12} /> R²</div>
          <div className="fc-kpi-value">{bestMetrics.r2}</div>
          <div className="fc-kpi-note">Share of variance explained</div>
        </div>
      </div>

      {/* Main forecast chart */}
      <div className="fc-panel">
        <div className="fc-panel-head">
          <div>
            <div className="fc-eyebrow">Forecast</div>
            <div className="fc-panel-title">Actual revenue, backtest fit, and {RESULTS.forecast_horizon}-month forecast</div>
          </div>
          <div className="fc-panel-note">The shaded cone is an ~80% confidence range that widens with distance from "today" — forecasts further out carry more uncertainty.</div>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={chartData} margin={{ top: 6, right: 12, left: 0, bottom: 0 }}>
            <defs>
              <linearGradient id="fcConeFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={T.amber} stopOpacity={0.28} />
                <stop offset="100%" stopColor={T.amber} stopOpacity={0.04} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke={T.lineSoft} vertical={false} />
            <XAxis dataKey="label" stroke={T.faint} tick={{ fontSize: 11, fontFamily: "IBM Plex Mono" }} axisLine={{ stroke: T.line }} tickLine={false} />
            <YAxis stroke={T.faint} tick={{ fontSize: 11, fontFamily: "IBM Plex Mono" }} axisLine={false} tickLine={false} tickFormatter={(v) => fmtCurrency(v)} width={62} />
            <Tooltip content={<ChartTooltip />} />
            <ReferenceLine x={todayLabel} stroke={T.faint} strokeDasharray="2 3" label={{ value: "Today", position: "insideTopRight", fill: T.dim, fontSize: 10.5, fontFamily: "IBM Plex Mono" }} />
            <Area dataKey="lower" stroke="none" fill="transparent" stackId="cone" />
            <Area dataKey="bandWidth" stroke="none" fill="url(#fcConeFill)" stackId="cone" />
            <Line dataKey="actual" name="Actual" stroke={T.mint} strokeWidth={2.2} dot={false} connectNulls={false} />
            <Line dataKey="predicted" name="Backtest prediction" stroke={T.sky} strokeWidth={1.8} strokeDasharray="4 3" dot={false} connectNulls={false} />
            <Line dataKey="forecast" name="Forecast" stroke={T.amber} strokeWidth={2.2} strokeDasharray="5 4" dot={false} connectNulls={true} />
          </ComposedChart>
        </ResponsiveContainer>
        <div className="fc-legend-row">
          <span className="fc-legend-item"><span className="fc-legend-swatch" style={{ background: T.mint }} />Actual history</span>
          <span className="fc-legend-item"><span className="fc-legend-swatch fc-legend-dashed" style={{ color: T.sky }} />Backtest prediction (last {RESULTS.holdout_months} mo.)</span>
          <span className="fc-legend-item"><span className="fc-legend-swatch fc-legend-dashed" style={{ color: T.amber }} />Forecast</span>
          <span className="fc-legend-item"><span className="fc-legend-swatch" style={{ background: T.amber, opacity: 0.3 }} />Confidence range</span>
        </div>
      </div>

      {/* Model comparison + drivers */}
      <div className="fc-grid-2">
        <div className="fc-panel">
          <div className="fc-eyebrow">Model selection</div>
          <div className="fc-panel-title" style={{ marginBottom: 12 }}>Accuracy by model (holdout MAE, lower is better)</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={modelBarData} layout="vertical" margin={{ top: 0, right: 16, left: 0, bottom: 0 }}>
              <CartesianGrid stroke={T.lineSoft} horizontal={false} />
              <XAxis type="number" stroke={T.faint} tick={{ fontSize: 10.5, fontFamily: "IBM Plex Mono" }} axisLine={false} tickLine={false} tickFormatter={(v) => fmtCurrency(v)} />
              <YAxis type="category" dataKey="model" stroke={T.faint} tick={{ fontSize: 11.5, fontFamily: "IBM Plex Sans" }} axisLine={false} tickLine={false} width={110} />
              <Tooltip content={<BarTooltip fmt={fmtCurrency} />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
              <Bar dataKey="mae" radius={[0, 4, 4, 0]} maxBarSize={20}>
                {modelBarData.map((d) => (
                  <Cell key={d.model} fill={d.model === bestModel ? T.mint : T.panel2} stroke={d.model === bestModel ? T.mint : T.line} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="fc-panel-note" style={{ textAlign: "left", maxWidth: "none", marginTop: 6 }}>
            Note: tree-based models (Random Forest, Gradient Boosting) can't extrapolate a rising trend past the range they were trained on, so a simpler trend-aware Linear Regression beat them on this dataset — more history or trend-detrending would likely close that gap.
          </div>
        </div>

        <div className="fc-panel">
          <div className="fc-eyebrow">Explainability</div>
          <div className="fc-panel-title" style={{ marginBottom: 14 }}>What's driving the forecast</div>
          <div className="fc-driver-list">
            {driverData.map((d) => (
              <div className="fc-driver-row" key={d.name}>
                <span className="fc-driver-name">{d.name}</span>
                <div className="fc-driver-track"><div className="fc-driver-fill" style={{ width: (d.value * 100) + "%" }} /></div>
                <span className="fc-driver-val">{(d.value * 100).toFixed(0)}%</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Residuals + forecast table */}
      <div className="fc-grid-2">
        <div className="fc-panel">
          <div className="fc-eyebrow">Diagnostic</div>
          <div className="fc-panel-title" style={{ marginBottom: 14 }}>Backtest residuals (actual − predicted)</div>
          <div className="fc-resid-list">
            {residuals.map((r) => {
              const pct = (Math.abs(r.residual) / maxAbsResidual) * 50;
              const isPos = r.residual >= 0;
              return (
                <div className="fc-resid-row" key={r.label}>
                  <span className="fc-resid-label">{r.label}</span>
                  <div className="fc-resid-track">
                    <div className="fc-resid-center" />
                    <div
                      className="fc-resid-fill"
                      style={{
                        left: isPos ? "50%" : (50 - pct) + "%",
                        width: pct + "%",
                        background: isPos ? T.mint : T.coral,
                      }}
                    />
                  </div>
                  <span className="fc-resid-val" style={{ color: isPos ? T.mint : T.coral }}>{isPos ? "+" : ""}{fmtCurrency(r.residual)}</span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="fc-panel">
          <div className="fc-panel-head" style={{ marginBottom: 4 }}>
            <div>
              <div className="fc-eyebrow">Output</div>
              <div className="fc-panel-title">Forecast table</div>
            </div>
            <div className="fc-toggle-group">
              <button type="button" className={`fc-toggle-btn ${view === "chart" ? "active" : ""}`} onClick={() => setView("chart")}>Summary</button>
              <button type="button" className={`fc-toggle-btn ${view === "table" ? "active" : ""}`} onClick={() => setView("table")}>Full range</button>
            </div>
          </div>
          <table className="fc-table">
            <thead>
              <tr>
                <th>Month</th>
                <th className="fc-num">Forecast</th>
                {view === "table" && <th className="fc-num">Low</th>}
                {view === "table" && <th className="fc-num">High</th>}
              </tr>
            </thead>
            <tbody>
              {RESULTS.forecast.map((f) => (
                <tr key={f.date}>
                  <td>{monthLabel(f.date)}</td>
                  <td className="fc-num fc-mono">{fmtCurrencyFull(f.forecast)}</td>
                  {view === "table" && <td className="fc-num fc-mono" style={{ color: T.dim }}>{fmtCurrencyFull(f.lower)}</td>}
                  {view === "table" && <td className="fc-num fc-mono" style={{ color: T.dim }}>{fmtCurrencyFull(f.upper)}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Methodology */}
      <div className="fc-panel" style={{ marginBottom: 0 }}>
        <div className="fc-eyebrow">Methodology</div>
        <div className="fc-panel-title" style={{ marginBottom: 10 }}>How this forecast was built</div>
        <div className="fc-methodology">
          Historical data was cleaned (missing months linearly interpolated, outliers capped via rolling z-score), then engineered into trend, seasonal (Fourier), and lag/rolling-average features.
          <ul>
            <li>Models were compared on a <b>time-based holdout</b> of the last {RESULTS.holdout_months} months — never a random split, which would leak future information into training.</li>
            <li>The winning model ({bestModel}) was refit on all available history and forecast <b>recursively</b>, feeding each prediction back in as a lag feature for the next step.</li>
            <li>Confidence bands come from the backtest residual spread (±{fmtCurrency(RESULTS.residual_std)}) and widen with √(months ahead), reflecting growing uncertainty further into the future.</li>
          </ul>
        </div>
      </div>

      <div className="fc-footer" style={{ marginTop: 12 }}>Synthetic demonstration data · pipeline: pandas → feature engineering → scikit-learn (Linear Regression / Random Forest / Gradient Boosting)</div>
    </div>
  );
}
