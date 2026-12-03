import httpx
import pandas as pd
import streamlit as st

from app.config import settings
from app.evals import golden
from app.evals.evidence import current_pool
from app.evals.human import agreement, judge_feedback_summary, judgments_frame, missed_failures
from app.evals.judge_validation import VIEWS, gold_set, in_view, latest_ablation, matrix, production_rows
from app.evals.split import HOLDOUT_SHARE, balance
from app.monitor.rules import wilson
from components import owner_unlock, role
from lib import api, setup, tiles, track, user_key

setup("Judge validation", "⚖️")
st.markdown("## ⚖️ Judge Validation")
st.caption("Compare judge verdicts against a human-annotated gold set.")

DEFS = {
    "recall": "Of the answers a human judged wrong, the share the judge also failed. The judge's main job.",
    "precision": "Of the answers the judge failed, the share a human also judged wrong. Low means false alarms.",
    "agreement": "Share of gold-set answers where the judge and the human reached the same verdict.",
    "kappa": "Agreement corrected for chance: 1 is perfect, 0 is no better than chance.",
    "gold": "Answers the owner judged correct or wrong on the Golden set page (latest judgment per answer).",
    "chat": "Share of chat users who said they agree with the eval verdicts on an answer.",
    "missed": "Answers people judged wrong on the Golden set page where no automated check (rules or judge) failed.",
    "suite_recall": "Of the answers people judged wrong, the share at least one automated rule check also failed.",
}


def pct(v):
    return "—" if v is None else f"{v:.0%}"


owner_unlock()
is_owner = role() == "owner"
gold = gold_set()
abl = latest_ablation()
MODE_LABEL = {"without": "without evidence", "with": "with evidence (live pool)",
              "with_evidence_pool": "with evidence (evidence pool)"}


def ratio(v, num, den):
    """'62% (31–86%)' with a 95% Wilson interval, or '—'."""
    if v is None or not den:
        return "—"
    lo, hi = wilson(num / den, den)
    return f"{v:.0%} ({lo:.0%}–{hi:.0%})"


# ---- confusion matrix ---------------------------------------------------------------------
st.markdown("#### Confusion matrix")
rows = abl["rows"] if abl else production_rows()
view = st.radio("Answers", list(VIEWS), format_func=lambda v: f"{VIEWS[v]} ({sum(in_view(r, v) for r in rows)})",
                horizontal=True, label_visibility="collapsed", key="jv_view")
st.caption("**No answer key · real traffic** is the honest measure: the judge got no reviewed reference for these "
           "questions, like most chat traffic. Answers where it did get one are a sanity check: they should be "
           "near-perfect. Wrong answers are the positive class; ranges are 95% intervals.")
m = matrix(rows, "with", view)
if abl:
    st.caption(f"Latest evidence ablation ({abl['created_at']:%b %d %H:%M} UTC), the judge as it runs in Chat. Golden "
               "questions approved since then show up here only after the next run.")
else:
    st.caption("The live judge's stored verdicts on the gold set (only the answers it sampled). Run the evidence "
               "ablation to re-judge the whole set.")
tiles([
    ("Recall", ratio(m["recall"], m["tp"], m["tp"] + m["fn"]), f"{m['tp']} of {m['tp'] + m['fn']} wrong answers caught",
     False, DEFS["recall"]),
    ("Precision", ratio(m["precision"], m["tp"], m["tp"] + m["fp"]), f"{m['fp']} false alarms", False,
     DEFS["precision"]),
    ("Agreement", ratio(m["agreement"], m["tp"] + m["tn"], m["n"]), f"n = {m['n']}", False, DEFS["agreement"]),
    ("Cohen's κ", "—" if m["kappa"] is None else f"{m['kappa']:.2f}", "chance-corrected", False, DEFS["kappa"]),
    ("Gold set", str(len(gold)), "owner-annotated answers", False, DEFS["gold"]),
])
st.dataframe(pd.DataFrame({"judge: failed": [m["tp"], m["fp"]], "judge: passed": [m["fn"], m["tn"]]},
                          index=["human: wrong", "human: correct"]), use_container_width=True)
if view != "answer_key":
    k = matrix(rows, "with", "answer_key")
    if k["n"]:
        st.caption(f"Sanity check, answer key given: {k['tp']} of {k['tp'] + k['fn']} wrong answers caught, "
                   f"{k['fp']} false alarms (n = {k['n']}).")
if not m["n"]:
    st.info("No gold-set answers in this view yet. Judge answers on the Golden set page as owner (correct / wrong), "
            "then run the evidence ablation.")

# ---- ablation ----------------------------------------------------------------------------
st.markdown("#### Ablation: without vs with ground-truth evidence")
st.caption("The same gold set judged without evidence, with the live judge's evidence pool, and (while the live pool "
           "is all approved questions) with the evidence split only, so the cost of keeping the holdout from the judge "
           "is measured before switching. A measurement only; same answers as the view above.")
if abl:
    modes = abl["summary"].get("modes") or ["without", "with"]
    mats = {mode: matrix(abl["rows"], mode, view) for mode in modes}
    base = mats["without"]

    def fmt(key, v):
        if v is None:
            return "—"
        return f"{v:.2f}" if key == "kappa" else (f"{v:.0%}" if key in ("recall", "precision", "agreement") else str(v))

    def diff(key, x):
        if x[key] is None or base[key] is None:
            return "—"
        d = x[key] - base[key]
        return f"{d:+.2f}" if key == "kappa" else (f"{d:+.0%}" if key in ("recall", "precision", "agreement")
                                                    else f"{d:+d}")

    keys = [("recall", "Recall"), ("precision", "Precision"), ("agreement", "Agreement"), ("kappa", "Cohen's κ"),
            ("tp", "Wrong answers caught"), ("fn", "Wrong answers missed"), ("fp", "False alarms"),
            ("tn", "Correct answers passed")]
    table = {MODE_LABEL["without"]: [fmt(k, base[k]) for k, _ in keys]}
    for mode in modes[1:]:
        table[MODE_LABEL[mode]] = [fmt(k, mats[mode][k]) for k, _ in keys]
        table[f"diff ({MODE_LABEL[mode].removeprefix('with evidence ')})"] = [diff(k, mats[mode]) for k, _ in keys]
    st.dataframe(pd.DataFrame(table, index=[label for _, label in keys]), use_container_width=True)
    changed = [r for r in abl["rows"] if in_view(r, view) and len({r.get(mode) for mode in modes}) > 1]
    with st.expander(f"Verdicts that changed with evidence ({len(changed)})"):
        for r in changed:
            verdicts = " → ".join(f"{MODE_LABEL[mode]}: {'failed' if r.get(mode) else 'passed'}" for mode in modes)
            st.markdown(f"**{r['question']}**  \nhuman: {'wrong' if r['human_wrong'] else 'correct'} · {verdicts} · "
                        f"evidence: {r.get('evidence') or '—'}")
            st.caption(r.get("with_reasoning") or "")
    st.caption(f"Judge {abl['judge_model']} · live pool: {abl['summary'].get('pool', 'all')} · "
               f"{len(abl['evidence'])} approved golden questions in it at the time of the run · "
               f"cost \\${abl['cost_usd']:.2f}")
else:
    st.info("No evidence ablation yet.")

# ---- evidence / holdout split -------------------------------------------------------------------
with st.expander("Evidence / holdout split"):
    bal = balance(golden.load(("approved", "draft", "rejected")), gold)
    st.caption(f"Golden questions are split once into an **evidence** pool (the judge may get their reference) and a "
               f"**holdout** (~{HOLDOUT_SHARE:.0%}, never given to the judge), balanced by question type. The live "
               f"judge currently uses **{current_pool()}** approved questions (JUDGE_EVIDENCE_POOL).")
    for w in bal["warnings"]:
        st.warning(w)
    st.dataframe(pd.DataFrame(bal["by"]["qtype"]).T, use_container_width=True)
    st.caption("Gold-set verdicts per pool: " + " · ".join(
        f"{p}: {v['wrong']} wrong, {v['correct']} correct" for p, v in bal["gold_verdicts"].items()))
    st.caption("Before switching the live judge to the evidence pool: `python -m app.evals.split_impact` shows how "
               "much live traffic would lose its golden reference, and how the holdout's topics compare with traffic.")

status = api("GET", "/judge/ablation/status") or {}
if is_owner:
    run, note = st.columns([1, 3], vertical_alignment="center")
    note.caption(f"Re-judges the {len(gold)} gold-set answers without evidence, with the live evidence pool and, "
                 f"while that pool is all approved questions, with the evidence split only, using the live judge "
                 f"({settings.judge_model}). Changes nothing the judge uses. Charged to your daily budget.")
    if run.button("🧪 Run evidence ablation", type="primary", use_container_width=True,
                  disabled=bool(status.get("running")) or not gold):
        r = httpx.post(settings.api_url + "/judge/ablation", json={"user_key": user_key()},
                       headers={"X-Admin-Key": settings.admin_key or ""}, timeout=30)
        if r.status_code >= 400:
            st.error(str(r.json().get("detail", r.text)).replace("$", "\\$"))
        else:
            st.session_state.abl_was_running = True
            track("ablation_run", page="Judge validation")
            st.rerun()
else:
    st.caption("Only the owner can run the evidence ablation.")


@st.fragment(run_every=3 if status.get("running") else None)
def ablation_progress() -> None:
    cur = api("GET", "/judge/ablation/status") or {}
    if cur.get("running"):
        st.session_state.abl_was_running = True
        st.progress(cur["done"] / max(cur["total"], 1),
                    text=f"Running the evidence ablation… {cur['done']}/{cur['total']} judge calls")
    elif st.session_state.pop("abl_was_running", False):
        st.rerun()
    if cur.get("last_error"):
        st.error(f"The last evidence ablation failed: {cur['last_error']}")


ablation_progress()

# ---- human feedback ----------------------------------------------------------------------
st.markdown("#### Human feedback")
fb = judge_feedback_summary()
agr = agreement(judgments_frame())
miss = missed_failures()
tiles([
    ("Chat agreement rate", pct(fb["agree_rate"]), f"{fb['n']} answers rated · {fb['n_disagree']} disagreed", False,
     DEFS["chat"]),
    ("Failures the suite missed", str(len(miss)), "judged wrong by people, no check failed", len(miss) > 0,
     DEFS["missed"]),
    ("Suite catches human-flagged failures", pct(agr.get("eval_recall_on_human_flags")),
     f"{agr.get('both_flag', 0)} caught · {agr.get('human_only', 0)} missed by the rule checks", False,
     DEFS["suite_recall"]),
])
if len(miss):
    st.markdown("**Failures the suite should have caught**")
    st.dataframe(miss.drop(columns=["trace_id"]), hide_index=True, use_container_width=True,
                 column_config={"when": st.column_config.DatetimeColumn(format="MMM D HH:mm"),
                                "question": st.column_config.TextColumn(width="large")})
if not fb["disputed"].empty:
    top = fb["disputed"].head(5)
    st.caption("Most disputed checks in Chat: " + " · ".join(
        f"{r.evaluator} {r.total}× (✓ {r.said_pass} · ✗ {r.said_fail})" for r in top.itertuples()))
