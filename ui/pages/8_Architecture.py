import streamlit as st

from lib import palette, setup

setup("Architecture", "🧭")
P = palette()
st.markdown("## 🧭 How it's built, and why")
st.caption("Two parts: an agent that answers questions about grocery prices, and a judge that checks its answers. "
           "Every check on this site exists because of a specific way an answer, or the judge grading it, can go wrong.")

st.markdown(
    """
**Purpose: answer analytical questions about grocery prices in Israel, correctly, honestly, and with the method
shown.** For example: *"Which chain is really cheapest in Haifa?"*, *"Which products have the biggest gap between
chains?"*, *"How common are promotions at each chain?"* The answer is a plain-language headline for consumers, with
the method and SQL one click away for analysts. The data is a snapshot of the price files 8 chains must publish
under the Price Transparency law, refreshed as the chains publish and never served past 45 hours old.
"""
)

FONT = "IBM Plex Mono, Consolas, monospace"
HEAD = f"""
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.6; compound=true;
  node [shape=box, style="filled", fillcolor="@SURFACE", color="@INK", penwidth=1.2,
        fontcolor="@INK", fontname="{FONT}", fontsize=10, margin="0.2,0.08"];
  edge [color="@MUTED", fontcolor="@MUTED", fontname="{FONT}", fontsize=9];
"""
INPUTS = f'fontname="{FONT}"; fontsize=10; fontcolor="@MUTED"; style="dashed"; color="@MUTED";'
LOOP = f'fontname="{FONT}"; fontsize=10; fontcolor="@INK"; style="rounded,filled"; fillcolor="@TINT"; color="@INK"; ' \
       'penwidth=1.2;'


def themed(dot: str) -> str:
    dot = dot.replace("@HEAD", HEAD).replace("@INPUTS", INPUTS).replace("@LOOP", LOOP)
    dot = dot.replace("</TD>", "&#160;&#160;</TD>")  # Graphviz measures text narrower than the browser draws it
    for key in ("surface", "ink", "muted", "tint", "blue"):
        dot = dot.replace(f"@{key.upper()}", P[key])
    return dot


# ---------------------------------------------------------------- the agent
st.markdown("## 1 · The agent")
st.caption("One OpenAI function-calling loop. Each step the model must call a tool: it writes SQL, runs it, reads the "
           "result, and repeats until it submits a structured answer (at most 10 steps).")
st.graphviz_chart(
    themed("""
digraph Agent {
  @HEAD
  subgraph cluster_in {
    label="Inputs"; @INPUTS
    q  [label="User question"];
    sp [label="System prompt"];
    sc [label="Schema"];
  }

  subgraph cluster_loop {
    label="Agent loop · up to 10 steps"; @LOOP
    llm [label="LLM (tool call required)\\n\\n1. writes a SQL query\\n2. runs it\\n3. reads the result\\n→ again, or answer"];
  }

  db [shape=cylinder, label="DuckDB"];

  ans [shape=plain, label=<
    <TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="3" BGCOLOR="@SURFACE" COLOR="@INK">
      <TR><TD ALIGN="LEFT"><B>Answer object</B></TD></TR>
      <TR><TD ALIGN="LEFT">headline</TD></TR>
      <TR><TD ALIGN="LEFT">claims</TD></TR>
      <TR><TD ALIGN="LEFT">method</TD></TR>
      <TR><TD ALIGN="LEFT">assumptions · caveats</TD></TR>
      <TR><TD ALIGN="LEFT">chart spec (optional)</TD></TR>
      <TR><TD ALIGN="LEFT">declined</TD></TR>
    </TABLE>>];

  out [label="Answer in chat\\nheadline + claims\\ndetails · chart"];

  q -> llm [lhead=cluster_loop];
  sp -> llm [lhead=cluster_loop];
  sc -> llm [lhead=cluster_loop];
  llm -> db [label="run_sql(sql)", color="@BLUE", fontcolor="@BLUE"];
  db -> llm [label="rows + query id\\n(q1, q2, …)", style=dashed];
  llm -> ans [label="submit_answer", color="@BLUE", fontcolor="@BLUE"];
  ans -> llm [label="invalid → error,\\ntry again", style=dashed];
  ans -> out [label="render"];
}
"""),
    use_container_width=True,
)
st.markdown(
    """
- **Every number is a claim tied to a query id.** That's what makes the answer checkable: grounding re-runs the cited
  query and looks for the value in its result.
- **The schema is in the prompt**, so the model writes SQL against the real tables and the canonical metric macros
  (like the matched-basket chain price index).
- **Errors go back to the model**: a failing query or an answer that doesn't fit the schema is returned as a tool
  result, so it can fix it within the step budget. No answer after 10 steps counts as a failure.
- **Every run is saved as a trace** (question, every query with its result, the answer, tokens, latency), which is
  what the judge reads.

#### Design decisions
**Model-written SQL, safely.** The DuckDB connection is read-only, takes a single SELECT, has external access
disabled, a timeout and a row cap. Charts are declarative specs rendered by the app; no model-written code runs.

**Golden questions, not golden answers.** Prices change daily, so the golden set fixes *questions* with *reference
SQL*, and the expected answer is computed from today's snapshot. It starts from generated questions and grows from
real traffic: anyone can add an answer from the Golden set page, and every disagreement in Chat becomes a draft. The
owner reviews answers there (question, answer, trace, verdict), and one Save links the verdict to a golden item, which
is approved only when its reference SQL can be trusted. Agent Evals skips items without a reference instead of failing
them. Only approved items gate CI, and a selftest proves every scorer passes a perfect answer and fails a wrong one.

**Tested live, reviewed like traffic.** Agent Evals runs the live agent on the golden set in the background. Every
answer is saved as a *golden* trace, so it can be reviewed on the Golden set page, but it's kept out of the
live-traffic metrics and the human override rate. Its cost still counts toward spend.
"""
)

# ---------------------------------------------------------------- the judge
st.markdown("## 2 · The judge")
st.caption("Every answer goes through deterministic rule checks; a 30% sample also goes to an LLM judge (gpt-5) that "
           "gets independently retrieved ground truth. The judge is itself checked against the owner's verdicts.")
st.graphviz_chart(
    themed("""
digraph Judge {
  @HEAD
  subgraph cluster_in {
    label="Inputs"; @INPUTS
    trace  [label="Agent trace"];
    rubric [label="System prompt (Rubric)"];
    ev     [label="Golden set"];
  }

  l1 [label="Rule checks"];

  subgraph cluster_judge {
    label="LLM judge · gpt-5 · structured output"; @LOOP
    judge [label="reads question, queries\\nand answer against\\nthe rubric and evidence"];
  }

  verdict [shape=plain, label=<
    <TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="3" BGCOLOR="@SURFACE" COLOR="@INK">
      <TR><TD ALIGN="LEFT"><B>Verdict</B></TD></TR>
      <TR><TD ALIGN="LEFT">reasoning (written first)</TD></TR>
      <TR><TD ALIGN="LEFT">grounded: yes / no</TD></TR>
      <TR><TD ALIGN="LEFT">method_validity 1–5</TD></TR>
      <TR><TD ALIGN="LEFT">answers_question 1–5</TD></TR>
      <TR><TD ALIGN="LEFT">caveats_quality 1–5</TD></TR>
      <TR><TD ALIGN="LEFT">clarity 1–5</TD></TR>
    </TABLE>>];

  pf [label="Pass / fail\\ngroundedness · method ≥ 4\\nhelpfulness ≥ 4 · caveats ≥ 4"];
  db [shape=cylinder, label="Postgres\\ntraces · eval results"];

  trace -> l1 [label="100%"];
  trace -> judge [label="30% sample", lhead=cluster_judge, color="@BLUE", fontcolor="@BLUE"];
  rubric -> judge [lhead=cluster_judge];
  ev -> judge [lhead=cluster_judge, style=dashed];
  judge -> verdict;
  verdict -> pf;
  pf -> db;
  l1 -> db;
}
"""),
    use_container_width=True,
)

st.markdown(
    """
- **Rule checks first, on every answer.** They're cheap and exact: grounding re-runs each cited query and looks for
  the claimed value; method lint catches known traps; the canonical check compares a named cheapest chain with the
  matched-basket index.
- **The judge covers what rules can't see**: does it answer the question, is the method sound, are the caveats
  honest, is it clear. It writes its reasoning before the scores, and each score has anchored levels.
- **A stronger model than the agent** (gpt-5 judging gpt-5-mini), on a sample to keep cost down.
"""
)

st.markdown("#### Checking the judge")
st.caption("A judge that drifts lenient makes the agent look better than it is, so its verdicts are measured too.")
st.graphviz_chart(
    themed("""
digraph Check {
  @HEAD
  verdicts [shape=cylinder, label="Judge verdicts\\n(Postgres)"];

  subgraph cluster_val {
    label="Judge Validation page"; @LOOP
    jv    [label="Confusion matrix vs owner verdicts"];
    abl   [label="Evidence ablation"];
  }
  resp  [label="Agent responses"];
  owner [label="Golden set page"];
  evals [label="Agent Evals"];

  resp -> owner;
  owner -> jv [lhead=cluster_val];
  owner -> evals;

  subgraph cluster_mon {
    label="Background · judge monitor"; @INPUTS
    truth [label="Rule-check failures"];
    can   [label="16 canaries\\nknown verdicts"];
    mon   [label="Judge health checks"];
    truth -> mon; can -> mon;
  }
  alerts [label="Alerts"];

  verdicts -> jv [lhead=cluster_val];
  verdicts -> mon;
  mon -> alerts;
}
"""),
    use_container_width=True,
)
st.markdown(
    """

#### Design decisions
**Give the judge ground truth.** A judge that only sees the agent's own queries can check consistency, not
correctness. So it also gets records retrieved independently of the agent: the reviewed reference query of a matching
golden question, or the canonical chain price index for chain comparisons. When nothing reliable exists, it gets
nothing rather than a guess. A golden match needs a near-identical question naming the same cities, chains and numbers,
so a Haifa question never gets the Tel Aviv reference. The judge reads the approved golden questions directly, so
approving or editing one changes its evidence right away.

**Don't grade the judge with its own answer key.** Every owner verdict on the Golden set page is linked to a golden
question, and each question is split once into an **evidence** pool (the judge may get its reference) and a
**holdout** (~30%, never given to the judge), balanced by question type and never reassigned. Judge Validation's
headline is recall on answers the judge had no answer key for, on real traffic; answers where it had one are a sanity
check. For now the live judge still draws on every approved question (`JUDGE_EVIDENCE_POOL=all`). The owner's
**evidence ablation** re-judges the gold set without evidence, with the live pool, and with the evidence split only,
so the cost of keeping the holdout from the live judge is measured before switching it to `evidence`.
A wrong answer never lends its SQL to a reference, and the agent's SQL becomes one only when the owner confirms it.

**Evaluate the evaluator.** A judge that silently goes lenient makes the agent look *better*. Judge Validation compares
the judge with the owner's own verdicts on the gold set (recall first, since missing a wrong answer is the costly
error, with 95% intervals because the gold set is small). In the background, the rule checks act as free truth labels, 16 canaries with known verdicts are re-judged
daily, and flip rate and bias (answer length, Hebrew vs English) are tracked.

**Humans close the loop.** Chat visitors can agree or disagree with the verdicts; a disagreement becomes a draft
golden item, and failures no check caught are listed on Judge Validation.
"""
)

# ---------------------------------------------------------------- across both
st.markdown("## Across both")
st.markdown(
    """
### Failure modes → evals
| Failure mode | How it's caught |
|---|---|
| **Ungrounded number** (hallucinated or mis-copied) | **Grounding**: every claim cites a query id; the query is re-run and the value must be in its result |
| **Misleading method** (comparing chains on different baskets: Simpson's trap; wrong promo denominator) | **SQL method lint** + **canonical cross-check** against the matched-basket macro + judge method score |
| **Wrong SQL** | SQL health (errors, empty results), canonical cross-check |
| **Wrong answer to a known question** | **Golden-set test** on Agent Evals: the live agent against reviewed reference SQL on today's data |
| **Answering the unanswerable** (price history, online prices) | Decline check against the question classifier |
| **Silent ambiguity** | An ambiguous question must come with a stated assumption |
| **Misleading chart** | Chart lint: columns exist, bars start at zero, the type fits the data |
| **Wrong language, slow, expensive** | Language match, latency, cost per completed task |
| **A judge that's wrong** (too lenient or too strict) | **Judge Validation**: confusion matrix against the human-annotated gold set, recall first; canaries in the background |
| **Failures no check catches** | **Human feedback**: chat 👍 / 👎 on the verdicts and owner judgments on the Golden set page, listed on Judge Validation as failures the suite missed |

### Success criteria (separate, no composite score)
Shown on Agent Evals, each with its definition on hover:
- **Accuracy:** share of golden-set questions answered correctly in the latest live test.
- **Helpfulness:** the judge's 1–5 rating of whether an answer addresses the question.
- **Grounding · SQL health · Sound method · Correct declines:** the rule checks on live traffic.
- **Latency p95** and **cost per completed task** (agent + judge spend ÷ completed answers).
- **Human override rate:** share of human-reviewed answers judged wrong.

A composite would hide trade-offs, like a cheaper model that's less grounded.

### Operations
**Statistically honest alerts.** Background monitors track SLOs, anomalies, drift (PSI), canaries, data freshness and
spend. Freshness is checked only for the chains served today, so a chain dropped from the ingest doesn't stay stale
forever. Rate SLOs need n ≥ 20 and fire only when the whole 99% Wilson interval is past the SLO. Anomalies need z > 3
*and* a ≥ 50% effect. Alert quality is tested by replaying a seeded month with six incidents under five random seeds.

**A public demo with a budget.** Each visitor gets $1 of live LLM calls a day, across chat, golden-set runs and the
evidence ablation. Past it, chat is answered by a simulator that runs real SQL on the real snapshot, labelled as such,
and paid runs are refused. The evidence ablation is owner-only.

### Stack
Python · FastAPI (SSE, background jobs) · OpenAI SDK (function calling, Structured Outputs) · DuckDB · SQLAlchemy
(SQLite locally, Neon Postgres in production) · Streamlit + Plotly + Graphviz · GitHub Actions · Docker on Google
Cloud Run (built by Cloud Build on every push).
"""
)
