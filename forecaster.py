#!/usr/bin/env python3
"""gigi-forecaster: autonomous Metaculus forecasting bot.

Pipeline: list open questions in a tournament -> news_capture evidence bundle
-> Gemini (free tier) structured forecast, N runs, median -> calibration
shrinkage -> submit forecast + rationale comment with cited sources.

Compliance: fully autonomous, no human-in-the-loop tuning on live questions.
Secrets only via environment: METACULUS_TOKEN, GEMINI_API_KEY (or
GEMINI_API_KEY_FILE pointing at a key file), plus news_capture's optional
CURRENTS_API_KEY / TAVILY_API_KEY / GUARDIAN_API_KEY / EXA_API_KEY.

Usage:
  python forecaster.py --tournament bot-testing-area --limit 1 --dry-run
  python forecaster.py --tournament minibench --limit 20
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import news_capture  # noqa: E402

API = "https://www.metaculus.com/api"
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")
GEMINI_MODELS = [os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
                 "gemini-3.5-flash-lite"]
NUM_RUNS = int(os.getenv("FORECAST_RUNS", "3"))


# ---------------------------------------------------------------- secrets
def gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    path = os.getenv("GEMINI_API_KEY_FILE",
                     os.path.expanduser("~/workspace/tools/gemini-cli/api-key.txt"))
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def auth_headers() -> dict:
    token = os.getenv("METACULUS_TOKEN", "").strip()
    return {"Authorization": f"Token {token}"} if token else {}


# ---------------------------------------------------------------- metaculus
def list_open_questions(tournament: str, limit: int) -> list[dict]:
    params = {
        "limit": limit, "offset": 0, "order_by": "-hotness",
        "forecast_type": "binary,multiple_choice,numeric,discrete",
        "tournaments": [tournament], "statuses": "open",
        "include_description": "true",
    }
    r = requests.get(f"{API}/posts/", params=params,
                     headers=auth_headers(), timeout=60)
    r.raise_for_status()
    out = []
    for post in r.json().get("results", []):
        q = post.get("question")
        if q and q.get("status") == "open":
            q["_post_id"] = post["id"]
            out.append(q)
    return out


def submit_forecast(question_id: int, payload: dict) -> None:
    r = requests.post(f"{API}/questions/forecast/",
                      json=[{"question": question_id, "source": "api", **payload}],
                      headers=auth_headers(), timeout=60)
    print(f"  forecast POST -> {r.status_code}")
    if not r.ok:
        raise RuntimeError(r.text[:500])


def submit_comment(post_id: int, text: str) -> None:
    r = requests.post(f"{API}/comments/create/",
                      json={"text": text, "parent": None,
                            "included_forecast": True, "is_private": True,
                            "on_post": post_id},
                      headers=auth_headers(), timeout=60)
    print(f"  comment POST -> {r.status_code}")
    if not r.ok:
        raise RuntimeError(r.text[:500])


# ---------------------------------------------------------------- gemini
def call_gemini(prompt: str, temperature: float = 0.7) -> str:
    key = gemini_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set and key file unreadable")
    last_err = None
    for model in GEMINI_MODELS:
        for attempt in range(3):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model}:generateContent",
                    headers={"x-goog-api-key": key,
                             "Content-Type": "application/json"},
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {
                              "temperature": temperature,
                              "thinkingConfig": {"thinkingBudget": 2048},
                              "responseMimeType": "application/json"}},
                    timeout=180)
                if r.status_code in (429, 500, 503):
                    last_err = f"{model} HTTP {r.status_code}"
                    time.sleep(10 * (attempt + 1))
                    continue
                if not r.ok:  # e.g. 404 deprecated model: fail fast, next model
                    last_err = f"{model} HTTP {r.status_code}: {r.text[:200]}"
                    break
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            except requests.RequestException as e:
                last_err = f"{model}: {e}"
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Gemini failed: {last_err}")


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


# ---------------------------------------------------------------- prompts
CALIBRATION = """Calibration rules (follow strictly):
- Start from the base rate / status quo: most things do not change. Only move
  away from the base rate as far as concrete evidence in the bundle justifies.
- Avoid extreme probabilities. Unless the outcome is already essentially
  decided by facts in evidence, stay within 3%-97%; 1% or 99% needs
  near-certainty, which news rarely provides.
- Weight recent, specific, primary-source evidence over speculation and
  over your prior knowledge, which may be stale. Today is {today}.
- If the evidence bundle is thin or irrelevant, say so and stay close to the
  base rate rather than inventing facts. Never cite sources not in the bundle.
- Consider how the resolution criteria could resolve unexpectedly (fine print,
  source disputes, timing) and leave probability mass for that."""

BINARY_SCHEMA = """Reply with ONLY a JSON object:
{"base_rate": "<one sentence>", "key_evidence": ["<fact> [source n]", ...],
 "yes_scenario": "<one sentence>", "no_scenario": "<one sentence>",
 "probability_yes": <number 0-100>}"""

MC_SCHEMA = """Reply with ONLY a JSON object:
{"base_rate": "<one sentence>", "key_evidence": ["<fact> [source n]", ...],
 "probabilities": {"<option exactly as listed>": <number 0-100>, ...}}
Probabilities must cover every option and sum to 100. Leave at least 2% on
every option unless it is essentially impossible."""

NUMERIC_SCHEMA = """Reply with ONLY a JSON object:
{"base_rate": "<one sentence>", "key_evidence": ["<fact> [source n]", ...],
 "percentiles": {"10": <number>, "20": <number>, "40": <number>,
                 "60": <number>, "80": <number>, "90": <number>}}
Percentile values must be strictly increasing, in the question's units, plain
numbers (no commas, no scientific notation). Set wide 10-90 intervals:
forecasters are systematically overconfident, so widen yours."""


def evidence_text(bundle: dict) -> str:
    lines = []
    for i, a in enumerate(bundle.get("articles", []), 1):
        body = (a.get("body") or a.get("summary") or "")[:1200]
        lines.append(f"[source {i}] {a.get('title','')} "
                     f"({a.get('source','')}, {a.get('published','')}) "
                     f"{a.get('url','')}\n{body}")
    for m in bundle.get("polymarket", []):
        lines.append(f"[prediction market] {m}")
    return "\n\n".join(lines) or "(no relevant news found)"


def build_prompt(q: dict, bundle: dict) -> str:
    today = datetime.date.today().isoformat()
    common = f"""You are an autonomous forecasting bot competing on Metaculus.
Forecast this question as accurately as possible.

Question: {q['title']}
Type: {q['type']}
Closes: {q.get('scheduled_close_time')}
Background: {(q.get('description') or '')[:3000]}
Resolution criteria: {(q.get('resolution_criteria') or '')[:3000]}
Fine print: {(q.get('fine_print') or '')[:1500]}
"""
    if q["type"] == "multiple_choice":
        common += f"Options: {q.get('options')}\n"
    if q["type"] in ("numeric", "discrete"):
        s = q.get("scaling") or {}
        common += (f"Units: {q.get('unit') or 'infer from question'}. "
                   f"Range: {s.get('range_min')} to {s.get('range_max')} "
                   f"(lower bound {'open' if q.get('open_lower_bound') else 'closed'}, "
                   f"upper bound {'open' if q.get('open_upper_bound') else 'closed'}).\n")
    schema = {"binary": BINARY_SCHEMA, "multiple_choice": MC_SCHEMA}.get(
        q["type"], NUMERIC_SCHEMA)
    return (common + "\nEvidence bundle (recent news, numbered for citation):\n"
            + evidence_text(bundle) + "\n\n"
            + CALIBRATION.format(today=today) + "\n\n" + schema)


# ---------------------------------------------------------------- calibration
def shrink_binary(p: float, factor: float = 0.85) -> float:
    """Logit-shrink toward 50% and clamp: LLMs are overconfident at
    extremes, but genuinely rare events must stay rare."""
    p = min(0.995, max(0.005, p))
    logit = math.log(p / (1 - p)) * factor
    return min(0.99, max(0.01, 1 / (1 + math.exp(-logit))))


def aggregate_binary(raw: list[float]) -> float:
    """Mean-pool runs, then dispersion-aware shrinkage.

    Backtest (backtest_calibration.py, 60k synthetic questions, 4
    overconfidence/noise regimes): old median+shrink0.9 logloss 0.5846,
    this variant 0.5716, best or near-best in every regime. Runs that
    disagree in logit space signal real uncertainty, so shrink harder
    (factor 0.85 - 0.12*spread, floored at 0.45)."""
    def logit(p):
        p = min(0.995, max(0.005, p))
        return math.log(p / (1 - p))
    spread = max(logit(r) for r in raw) - min(logit(r) for r in raw)
    factor = max(0.45, 0.85 - 0.12 * spread)
    return shrink_binary(statistics.mean(raw), factor)


def shrink_mc(probs: dict) -> dict:
    n = len(probs)
    mixed = {k: 0.90 * v + 0.10 / n for k, v in probs.items()}  # backtest: 10% mix > 5%
    total = sum(mixed.values())
    return {k: v / total for k, v in mixed.items()}


def normalize_rounded(probs: dict, digits: int = 4) -> dict:
    """Round probabilities for submission while keeping the sum exactly 1.0.

    Rounding each value independently drifts the total (e.g. 1.0001),
    which Metaculus rejects ("Values must sum to 1.0"). Put the residual
    on the largest probability, where it distorts least."""
    total = sum(probs.values()) or 1.0
    out = {k: round(v / total, digits) for k, v in probs.items()}
    residual = round(1.0 - sum(out.values()), digits)
    if residual:
        top = max(out, key=out.get)
        out[top] = round(out[top] + residual, digits)
    return out


def widen_percentiles(pct: dict) -> dict:
    """Widen around the interpolated median by 15%."""
    median = (pct[40] + pct[60]) / 2
    return {k: median + 1.15 * (v - median) for k, v in pct.items()}


def repair_percentiles(pct: dict) -> dict:
    """Enforce strictly increasing percentiles instead of dropping the
    question: noisy runs made ~30% of simulated numeric questions
    non-monotonic (backtest_calibration.py); repair loses 0%."""
    keys = sorted(pct)
    vals = [float(pct[k]) for k in keys]
    gap = max(abs(max(vals) - min(vals)) * 0.001, 1e-9)
    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            vals[i] = vals[i - 1] + gap
    return dict(zip(keys, vals))


# ---------------------------------------------------------------- numeric CDF
def _cdf_location(value: float, lo: float, hi: float,
                  zero_point: float | None) -> float:
    if zero_point is None:
        return (value - lo) / (hi - lo)
    deriv = (hi - zero_point) / (lo - zero_point)
    v = max(value, zero_point + 1e-9)
    return (math.log((v - lo) * (deriv - 1) + (hi - lo))
            - math.log(hi - lo)) / math.log(deriv)


def build_cdf(pct: dict, q: dict) -> list[float]:
    """Declared percentiles -> standardized CDF list (201 pts, discrete fewer).
    Pure-python reimplementation of the official template's approach."""
    s = q.get("scaling") or {}
    lo, hi = float(s["range_min"]), float(s["range_max"])
    zero = s.get("zero_point")
    open_lo = bool(q.get("open_lower_bound"))
    open_hi = bool(q.get("open_upper_bound"))
    size = (int(s["inbound_outcome_count"]) + 1
            if q["type"] == "discrete" else 201)

    pts = sorted((p / 100.0, float(v)) for p, v in pct.items())
    # bound anchors (mirrors template _add_explicit_upper_lower_bound_percentiles)
    anchors = dict(pts)
    pmin, pmax = pts[0][0], pts[-1][0]
    if open_lo:
        anchors[pmin / 2] = lo
    else:
        anchors[0.0] = lo
    if open_hi:
        anchors[1 - (1 - pmax) / 2] = hi
    else:
        anchors[1.0] = hi
    mapping = sorted((_cdf_location(v, lo, hi, zero), p)
                     for p, v in anchors.items())

    def cdf_at(x: float) -> float:
        if x <= mapping[0][0]:
            return mapping[0][1]
        for (x0, y0), (x1, y1) in zip(mapping, mapping[1:]):
            if x0 <= x <= x1:
                return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return mapping[-1][1]

    cdf = [cdf_at(i / (size - 1)) for i in range(size)]
    # Percentiles widened past a bound can make the raw CDF non-monotonic;
    # clamp to [0, 1] and enforce non-decreasing before standardizing.
    for i, f in enumerate(cdf):
        cdf[i] = min(1.0, max(0.0, f))
        if i:
            cdf[i] = max(cdf[i], cdf[i - 1])
    # Standardize exactly like the official template, in PMF space, so
    # total probability mass is conserved: first point + interior steps
    # + mass above the last point == 1.0, and a closed upper bound ends
    # at exactly 1.0. (The old smoothing passes pushed the last point
    # to 1.0001, which Metaculus rejects.)
    scale_lo = 0.0 if open_lo else cdf[0]
    scale_hi = 1.0 if open_hi else cdf[-1]
    span = (scale_hi - scale_lo) or 1.0
    out = []
    for i, f in enumerate(cdf):
        loc = i / (size - 1)
        r = (f - scale_lo) / span
        if open_lo and open_hi:
            out.append(0.988 * r + 0.01 * loc + 0.001)
        elif open_lo:
            out.append(0.989 * r + 0.01 * loc + 0.001)
        elif open_hi:
            out.append(0.989 * r + 0.01 * loc)
        else:
            out.append(0.99 * r + 0.01 * loc)
    # PMF with the outside-bound masses as first/last entries.
    pmf = [out[0]] + [b - a for a, b in zip(out, out[1:])] + [1.0 - out[-1]]
    cap = 0.19 * 200 / (size - 1)  # template cap incl. wiggle room

    def capped(scale: float) -> list[float]:
        return ([pmf[0]] + [min(cap, scale * v) for v in pmf[1:-1]]
                + [pmf[-1]])

    lo_s = hi_s = 1.0
    while sum(capped(hi_s)) < 1.0:
        hi_s *= 1.2
    for _ in range(100):  # bisect scale so capped PMF sums to 1
        scale = 0.5 * (lo_s + hi_s)
        s = sum(capped(scale))
        if s < 1.0:
            lo_s = scale
        else:
            hi_s = scale
        if s == 1.0 or hi_s - lo_s < 2e-5:
            break
    pmf = capped(scale)
    interior = sum(pmf[1:-1]) or 1.0
    factor = (out[-1] - out[0]) / interior
    pmf[1:-1] = [v * factor for v in pmf[1:-1]]
    result, running = [], 0.0
    for v in pmf[:-1]:  # back to CDF space, dropping above-bound mass
        running += v
        result.append(running)
    result = [round(v, 10) for v in result]
    # Rounding must never break strict increase or overshoot 1.0: fix
    # ties by nudging earlier points down, never the last point up.
    for i in range(len(result) - 2, -1, -1):
        if result[i] >= result[i + 1]:
            result[i] = round(result[i + 1] - 1e-6, 10)
    if not open_hi:
        result[-1] = 1.0
    return result


def validate_cdf(cdf: list[float], q: dict) -> None:
    s = q.get("scaling") or {}
    expected = (int(s["inbound_outcome_count"]) + 1
                if q["type"] == "discrete" else 201)
    assert len(cdf) == expected, f"cdf len {len(cdf)} != {expected}"
    assert all(0 <= v <= 1 for v in cdf), "cdf out of [0,1]"
    assert cdf[0] > 0 or not q.get("open_lower_bound"), "open lower: no mass"
    if not q.get("open_upper_bound"):
        assert cdf[-1] == 1.0, f"closed upper: last point {cdf[-1]} != 1.0"
    else:
        assert cdf[-1] < 1, "open upper: no mass above bound"
    assert all(b > a for a, b in zip(cdf, cdf[1:])), "cdf not increasing"
    cap = 0.2 * 200 / (len(cdf) - 1)
    assert max(b - a for a, b in zip(cdf, cdf[1:])) <= cap + 1e-6, "pmf cap"


# ---------------------------------------------------------------- forecast one
def forecast_question(q: dict, runs: int) -> tuple[dict, str]:
    bundle = news_capture.capture(q["title"])
    prompt = build_prompt(q, bundle)
    results, errors = [], []
    for i in range(runs):
        try:
            results.append(parse_json(call_gemini(prompt, 0.6 + 0.2 * i)))
        except Exception:
            try:  # one retry at low temperature: bad JSON != lost run
                results.append(parse_json(call_gemini(prompt, 0.3)))
            except Exception as e:  # keep going with what we have
                errors.append(str(e)[:200])
    if not results:
        raise RuntimeError(f"all {runs} Gemini runs failed: {errors}")

    qtype = q["type"]
    if qtype == "binary":
        raw = [min(100, max(0, float(r["probability_yes"]))) / 100
               for r in results]
        p = aggregate_binary(raw)
        payload = {"probability_yes": round(p, 4),
                   "probability_yes_per_category": None,
                   "continuous_cdf": None}
        headline = f"Probability Yes: {p:.1%} (runs: {[f'{x:.0%}' for x in raw]})"
    elif qtype == "multiple_choice":
        options = q["options"]
        med = {}
        for opt in options:
            vals = [float(r["probabilities"][opt]) for r in results
                    if opt in r.get("probabilities", {})]
            med[opt] = statistics.mean(vals) if vals else 100 / len(options)  # mean pool: backtest logloss 1.058 vs median 1.073
        total = sum(med.values()) or 1
        probs = shrink_mc({k: v / total for k, v in med.items()})
        payload = {"probability_yes": None,
                   "probability_yes_per_category": normalize_rounded(probs),
                   "continuous_cdf": None}
        headline = "Probabilities: " + ", ".join(
            f"{k} {v:.1%}" for k, v in probs.items())
    else:  # numeric / discrete
        med = {}
        for p in (10, 20, 40, 60, 80, 90):
            vals = [float(r["percentiles"][str(p)]) for r in results
                    if str(p) in r.get("percentiles", {})]
            if not vals:
                raise RuntimeError(f"no percentile {p} in Gemini output")
            med[p] = statistics.median(vals)
        med = repair_percentiles(med)
        cdf = build_cdf(widen_percentiles(med), q)
        validate_cdf(cdf, q)
        payload = {"probability_yes": None,
                   "probability_yes_per_category": None,
                   "continuous_cdf": cdf}
        headline = "Percentiles: " + ", ".join(
            f"P{p}={med[p]:g}" for p in sorted(med))

    best = results[0]
    sources = "\n".join(
        f"- [{a.get('title','')}]({a.get('url','')}) ({a.get('source','')})"
        for a in bundle.get("articles", [])[:8])
    comment = (f"**{headline}**\n\n"
               f"Base rate: {best.get('base_rate','')}\n\n"
               f"Key evidence:\n"
               + "\n".join(f"- {e}" for e in best.get("key_evidence", []))
               + (f"\n\nYes scenario: {best['yes_scenario']}\n"
                  f"No scenario: {best['no_scenario']}"
                  if qtype == "binary" and best.get("yes_scenario") else "")
               + f"\n\nSources consulted:\n{sources or '- (none found)'}"
               + "\n\n*Autonomous bot (gigi-forecaster): news evidence bundle "
                 "+ Gemini, median of "
               + f"{len(results)} runs, calibration-shrunk. No human input.*")
    return payload, comment


# ---------------------------------------------------------------- state/main
def load_state() -> dict:
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"forecasted": {}}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tournament", default="minibench")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--runs", type=int, default=NUM_RUNS)
    ap.add_argument("--dry-run", action="store_true",
                    help="forecast but do not submit")
    ap.add_argument("--force", action="store_true",
                    help="re-forecast questions already in state")
    ap.add_argument("--time-budget-minutes", type=float, default=40,
                    help="stop starting new questions after this many "
                         "minutes so the CI job can persist state "
                         "(0 = no budget)")
    args = ap.parse_args()

    if not args.dry_run and not os.getenv("METACULUS_TOKEN"):
        print("METACULUS_TOKEN not set: cannot submit. "
              "Re-run with --dry-run, or set the token env var.")
        return 2

    state = load_state()
    questions = list_open_questions(args.tournament, args.limit)
    # Answer the questions closing soonest first: MiniBench questions are
    # only open ~3h, hotness order could let an urgent one expire.
    questions.sort(key=lambda q: q.get("scheduled_close_time") or "9999")
    started = time.monotonic()
    print(f"{args.tournament}: {len(questions)} open questions")
    done = skipped = failed = 0
    for q in questions:
        if (args.time_budget_minutes > 0
                and (time.monotonic() - started) / 60
                >= args.time_budget_minutes):
            print("time budget reached; remaining questions next poll")
            break
        qid = str(q["id"])
        if qid in state["forecasted"] and not args.force:
            skipped += 1
            continue
        print(f"[{q['type']}] {q['id']} {q['title'][:90]}")
        try:
            payload, comment = forecast_question(q, args.runs)
        except Exception as e:
            print(f"  FAILED: {e}")
            failed += 1
            continue
        summary = {k: (f"<cdf {len(v)} pts>" if k == "continuous_cdf" and v
                       else v) for k, v in payload.items()}
        print(f"  payload: {summary}")
        print("  comment:\n" + "\n".join(
            "    " + line for line in comment.splitlines()))
        if args.dry_run:
            print("  DRY RUN: not submitted")
            done += 1
            continue
        try:
            submit_forecast(q["id"], payload)
        except Exception as e:
            print(f"  SUBMIT FAILED: {e}")
            failed += 1
            continue
        # Persist dedup state before the comment step: if the comment (or
        # the CI job) dies after the forecast landed, the next poll must
        # not submit a duplicate forecast/comment for this question.
        state["forecasted"][qid] = {
            "tournament": args.tournament,
            "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "title": q["title"][:120]}
        save_state(state)
        try:
            submit_comment(q["_post_id"], comment)
        except Exception as e:
            print(f"  COMMENT FAILED (forecast already in): {e}")
            failed += 1
            continue
        done += 1
    print(f"done={done} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
