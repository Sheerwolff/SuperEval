"""Shared UI helpers: API client, cached data loaders, theme and chart styling."""
from __future__ import annotations

import hashlib
import sys
import uuid
from datetime import timedelta
from html import escape
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.db import init_db, utcnow  # noqa: E402
from app.monitor.aggregates import METRIC_LABELS, load_evals, load_traces, metric_value, timeseries  # noqa: E402

# "Receipt" identity: thermal paper, black ink, stamp red for misses. One token set per mode; the
# Streamlit theme in .streamlit/config.toml uses the same hexes. Red and green are reserved for fail/pass.
RECEIPT = {
    "light": {"paper": "#f6f3ea", "surface": "#fffefa", "ink": "#1c1b19", "muted": "#6e685b", "rule": "#cfc8b6",
              "rule_soft": "#e2dccd", "tint": "#efeadd", "red": "#d7263d", "red_bg": "#fbe1e3", "green": "#2f7d32",
              "green_bg": "#e3f0dc", "amber": "#9a6b00", "amber_bg": "#f6ead0", "blue": "#2b4c7e"},
    "dark": {"paper": "#161514", "surface": "#1f1e1c", "ink": "#ece7da", "muted": "#9a9384", "rule": "#3a3731",
             "rule_soft": "#2e2c28", "tint": "#26241f", "red": "#ff6b7d", "red_bg": "#3a1a1e", "green": "#7bc47f",
             "green_bg": "#1e2e1f", "amber": "#e0b44c", "amber_bg": "#33290f", "blue": "#8fb0e3"},
}
# Series: ink first, then carbon blue and stamp-pad colors.
_SERIES = {
    "light": {"v1": "#1c1b19", "v2": "#2b4c7e", "v3": "#b8860b", "all": "#1c1b19"},
    "dark": {"v1": "#ece7da", "v2": "#8fb0e3", "v3": "#e0b44c", "all": "#ece7da"},
}
CATEGORICAL = {
    "light": ["#1c1b19", "#d7263d", "#2b4c7e", "#5c7a29", "#b8860b", "#7a3e65", "#2a7a78", "#8a8478"],
    "dark": ["#ece7da", "#ff6b7d", "#8fb0e3", "#a8c46a", "#e0b44c", "#d08ab8", "#6cc4c1", "#9a9384"],
}
STATUS = {"good": "#2f7d32", "warning": "#b8860b", "serious": "#c2571a", "critical": "#d7263d"}
SEVERITY = {"critical": ("critical", "🔴"), "warn": ("serious", "🟠"), "info": ("warning", "🟡")}


def mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def palette() -> dict:
    return RECEIPT[mode()]


def ink() -> dict:
    """Chart chrome for the active theme (the theme switch reloads the page, so mode() is current)."""
    p = palette()
    return {"primary": p["ink"], "secondary": p["muted"], "muted": p["muted"], "grid": p["rule_soft"],
            "axis": p["rule"], "surface": p["surface"], "band": p["tint"]}


def _theme_tokens() -> str:
    """CSS custom properties for the active mode; theme.css only references these."""
    p = palette()
    return ":root{" + "".join(f"--pw-{k.replace('_', '-')}:{v};" for k, v in p.items()) + "}"


def series() -> dict:
    # mode() only drives series hues; both steps read on either background
    return _SERIES[mode()]


def setup(title: str, icon: str = "📊") -> None:
    st.set_page_config(page_title=f"{title} · SuperEval", page_icon=icon, layout="wide")
    init_db()
    css = (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}{_theme_tokens()}</style>", unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### 🛒 SuperEval")
        st.caption("Production-grade evals for an AI agent answering questions about [Israeli supermarket prices](https://www.gov.il/he/pages/cpfta_prices_regulations).")
        st.caption("Analyst: " + (f"OpenAI `{settings.agent_model}`" if settings.live_llm else "simulated (no API key)")
                   + f" · judge `{settings.judge_model}`")
        theme_switch()
        st.divider()
        from components import connect_compact

        connect_compact()
    track_page_view(title)


PAGES = ["", "Chat", "Price_Explorer", "Agent_Evals", "Judge_Validation", "Architecture",
         "Golden_Set"]
THEMES = {"☀️ Light": "Light", "🌙 Dark": "Dark", "💻 Auto": "System"}


def theme_switch() -> None:
    """Explicit theme control. Streamlit has no API to change the theme from Python, but it keeps the
    visitor's choice in localStorage ("stActiveTheme-/<page>-v2"), so we write that for every page and
    reload. Needs both [theme.light] and [theme.dark] in .streamlit/config.toml."""
    current = "🌙 Dark" if mode() == "dark" else "☀️ Light"
    choice = st.segmented_control("Theme", list(THEMES), default=current, key="pw_theme",
                                  label_visibility="collapsed")
    if choice and choice != current and st.session_state.get("pw_theme_applied") != choice:
        st.session_state.pw_theme_applied = choice
        value = THEMES[choice]
        keys = [f"stActiveTheme-/{p}-v2" for p in PAGES]
        import streamlit.components.v1 as components

        components.html(
            "<script>const ls = window.parent.localStorage;"
            f"for (const k of {keys!r}) ls.setItem(k, JSON.stringify({value!r}));"
            "for (const k of Object.keys(ls)) if (k.startsWith('stActiveTheme')) "
            f"ls.setItem(k, JSON.stringify({value!r}));"
            "window.parent.location.reload();</script>",
            height=0,
        )


def tiles(items: list[tuple]) -> None:
    """KPI tiles as a wrapping grid (reflows to 2 columns on phones). items: (label, value, sub, bad[, help]);
    `help` adds an ⓘ next to the label that shows the definition on hover or tap."""
    html = ""
    for label, value, sub, bad, *rest in items:
        tip = ""
        if rest and rest[0]:
            tip = f" <span class='tip' tabindex='0' data-tip='{escape(rest[0], quote=True)}'>ⓘ</span>"
        html += (f"<div class='tile{' bad' if bad else ''}'><div class='label'>{label}{tip}</div>"
                 f"<div class='value'>{value}</div><div class='sub'>{sub}</div></div>")
    st.markdown(f"<div class='tile-grid'>{html}</div>", unsafe_allow_html=True)


def user_key() -> str:
    """Who pays for live LLM calls: a hash of the visitor's IP (first X-Forwarded-For hop behind a proxy). Streamlit
    reports no IP for localhost connections, so those share one 'localhost' key. Sent to the API, which only ever
    sees this server."""
    headers = st.context.headers or {}
    ip = str(headers.get("X-Forwarded-For") or "").split(",")[0].strip() or st.context.ip_address or "localhost"
    return hashlib.sha256(str(ip).encode()).hexdigest()[:32]


def session_id() -> str:
    """Random id of this browser session (a new one per page load/tab). Shared by every page, and stored on chat
    traces, so events and traces can be joined."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:12]
    return st.session_state.session_id


def track(event: str, page: str | None = None, **props) -> None:
    """Log one visitor event (never raises). `props` are event details, e.g. track("chat_feedback", agree=True)."""
    from app.monitor.events import log_event
    from components import role

    log_event(event, user_key=user_key(), session_id=session_id(), page=page, role=role(), props=props)


def track_page_view(page: str) -> None:
    """One page_view per page per browser session (Streamlit reruns the script on every click, so dedupe)."""
    seen = st.session_state.setdefault("_viewed_pages", set())
    if page not in seen:
        seen.add(page)
        track("page_view", page=page)


# ---- API ---------------------------------------------------------------
def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, settings.api_url + path, timeout=120, **kw)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as exc:
        st.error(f"API error on {path}: {exc}")
        return None


@st.cache_data(ttl=60, show_spinner=False)
def data_status() -> dict | None:
    """The served price data's freshness (/health "data"); None when the API is unreachable."""
    try:
        r = httpx.get(settings.api_url + "/health", timeout=10)
        r.raise_for_status()
        return r.json().get("data")
    except (httpx.HTTPError, ValueError):
        return None


def data_status_line() -> None:
    """One line: as of when, how many chains and products, and what's missing (app.data.freshness)."""
    d = data_status()
    if not d:
        return
    oldest = max((c["age_hours"] for c in d["chains"].values() if c["status"] in ("fresh", "aging")), default=None)
    line = (f"Prices: {len(d['served'])} chains, {d['n_products']:,} products"
            + (f", oldest {oldest:.0f}h old" if oldest is not None else "")
            + (" · committed sample (offline)" if d["source"] == "sample" else ""))
    if d["full"] or d["source"] == "sample":
        st.caption(line)
    else:
        st.warning(f"{line}. Not complete: {'; '.join(d['problems'])}.")


# ---- data ----------------------------------------------------------------
@st.cache_data(ttl=10, show_spinner=False)
def frames(days: float = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    since = utcnow() - timedelta(days=days)
    return load_traces(since), load_evals(since)


def kpis(evals: pd.DataFrame, traces: pd.DataFrame, metrics: list[str]) -> dict:
    return {m: metric_value(m, evals, traces) for m in metrics}


def fmt(metric: str, v: float | None) -> str:
    if v is None:
        return "—"
    if metric.endswith("_ms"):
        return f"{v / 1000:.1f}s"
    if metric == "cost_per_request":
        return f"${v:.4f}"
    if metric.startswith("judge_"):
        return f"{1 + 4 * v:.2f} / 5"
    return f"{v:.1%}"


# ---- charts ----------------------------------------------------------------
def base_layout(fig: go.Figure, height: int = 260, y_pct: bool = False, title: str | None = None) -> go.Figure:
    INK = ink()
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36 if title else 8, b=8),
        title=dict(text=title, font=dict(size=14), x=0, xanchor="left") if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono, ui-monospace, monospace", size=12, color=INK["primary"]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        hoverlabel=dict(font_size=12, font_family="IBM Plex Mono, ui-monospace, monospace",
                        bgcolor=INK["surface"], bordercolor=INK["axis"], font_color=INK["primary"]),
    )
    fig.update_xaxes(showgrid=False, linecolor=INK["axis"], tickfont=dict(color=INK["muted"]))
    fig.update_yaxes(gridcolor=INK["grid"], zeroline=False, tickfont=dict(color=INK["muted"]),
                     tickformat=".0%" if y_pct else None)
    return fig


def metric_chart(metric: str, evals: pd.DataFrame, traces: pd.DataFrame, freq: str = "3h",
                 by_version: bool = True, height: int = 240, threshold: float | None = None,
                 incidents: list[dict] | None = None) -> go.Figure:
    ts = timeseries(metric, evals, traces, freq=freq, by="agent_version" if by_version else None)
    INK, SERIES = ink(), series()
    fig = go.Figure()
    pct = metric not in ("latency_p95_ms", "cost_per_request") and not metric.startswith("judge_")
    if not ts.empty:
        groups = ts.groupby("agent_version") if by_version else [("all", ts)]
        for version, g in groups:
            g = g.sort_values("bucket")
            y = g.value if not metric.startswith("judge_") else 1 + 4 * g.value
            if metric.endswith("_ms"):
                y = g.value / 1000
            # versions are discontinuous in time; keep gaps instead of drawing across them
            full = pd.date_range(ts.bucket.min(), ts.bucket.max(), freq=freq)
            s = pd.Series(y.values, index=g.bucket).reindex(full)
            n = pd.Series(g.n.values, index=g.bucket).reindex(full)
            fig.add_trace(go.Scatter(
                x=full, y=s, name=version, mode="lines+markers" if s.notna().sum() < 40 else "lines",
                line=dict(width=2, color=SERIES.get(version, SERIES["all"])),
                marker=dict(size=8), connectgaps=False,
                customdata=n, hovertemplate="%{y:" + (".1%" if pct else ".2f") + "} (n=%{customdata})<extra>"
                + str(version) + "</extra>",
            ))
    if threshold is not None:
        t = threshold / 1000 if metric.endswith("_ms") else threshold
        fig.add_hline(y=t, line=dict(color=palette()["red"], width=1, dash="dot"),
                      annotation_text="SLO", annotation_position="top left",
                      annotation_font=dict(color=INK["muted"], size=11))
    for inc in incidents or []:
        # bands only; labels collide at dashboard widths, so pages list incidents in a caption
        fig.add_vrect(x0=inc["start"], x1=inc["end"], fillcolor=palette()["red_bg"], opacity=0.7, line_width=0)
    base_layout(fig, height=height, y_pct=pct, title=METRIC_LABELS.get(metric, metric))
    if metric.endswith("_ms"):
        fig.update_yaxes(ticksuffix="s")
    return fig


def incident_windows() -> list[dict]:
    """Seeded backfill incidents in absolute time (for chart annotations)."""
    from app.traffic.backfill import INCIDENTS

    today = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    for inc in INCIDENTS:
        d0 = today + timedelta(days=inc["day"])
        out.append({**inc, "start": d0 + timedelta(hours=inc["start"]), "end": d0 + timedelta(hours=inc["end"]),
                    "short": inc["kind"].replace("_", " ")})
    return out


def eval_badges(evals: list[dict]) -> str:
    chips = []
    for e in evals:
        if e["passed"] is None:
            continue
        cls = "ok" if e["passed"] else "bad"
        name = e["evaluator"].replace("judge_", "judge · ").replace("_", " ")
        extra = ""
        if e["evaluator"].startswith("judge_") and "raw" in e.get("details", {}):
            extra = f" {e['details']['raw']}/5"
        chips.append(f"<span class='chip chip-{cls}'>{'✓' if e['passed'] else '✗'} {name}{extra}</span>")
    return " ".join(chips)
