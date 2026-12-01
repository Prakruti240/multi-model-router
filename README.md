# Intelligent Multi-Model Routing System

Route every LLM request to the **cheapest model that is actually good enough
for it**, under an explicit cost / latency / quality policy — and be able to
explain the choice afterwards.

Routing all traffic to one strong model over-provisions the easy majority of
requests. Routing all of it to one cheap model fails the hard minority. This
service scores each request, works out the quality bar it genuinely demands,
and picks the best model under a named policy.

Measured on the shipped registry, mock provider, three representative requests:

| Request | Task | Complexity | Policy | Picked | Cost | vs flagship |
|---|---|---|---|---|---|---|
| "What is the capital of France?" | chat | 0.08 | `cost_saver` | `haiku-4.5` | $0.001457 | **90% less** |
| "Translate the release notes into Spanish" | translation | 0.23 | `cost_saver` | `haiku-4.5` | $0.001970 | **90% less** |
| "Analyse the trade-offs … derive a recommendation" | reasoning | 0.69 | `cost_saver` | `sonnet-5` | $0.014506 | **80% less** |
| (same hard request) | reasoning | 0.69 | `quality_first` | `opus-5` | $0.036265 | 50% less |

Aggregate over those three: **62.8% cost reduction** against always using the
most expensive capable model. The saving is *measured* per request against a
concrete counterfactual, not asserted — see [Measured savings](#measured-savings).

The last two rows are the point. The same cost-minimising policy escalates from
Haiku to Sonnet when the work demands it, and a quality-first policy escalates
again to Opus. A router that always picked the cheap model would just be a
discount coupon.

---

## Quickstart

Everything runs **offline on a deterministic mock provider by default** — no API
key, no network, no spend. The routing logic is the product; the model call sits
behind a seam.

```bash
python -m venv .venv
```

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
.venv\Scripts\python.exe -m pytest
```

Then either drive it from the CLI:

```bash
.venv\Scripts\python.exe -m router.cli compare "Analyse the trade-offs between patching our locators and rewriting them, and derive a recommendation"
```

or run the service and dashboard:

```bash
.venv\Scripts\python.exe -m router.cli serve
```

and open <http://127.0.0.1:8080/>.

### In VS Code

Open the `llm-router` folder, select the `.venv` interpreter, and press **F5**
(`Router: serve (hot reload)`). See [Running in VS Code](#running-in-vs-code).

---

## How a decision is made

Three phases, in order. Phase 1 decides what is *possible*, phase 2 decides what
is *best*, phase 3 explains itself.

### 1. Read the request — `router/features.py`

A transparent heuristic, not a model call: free, no added latency, cannot itself
fail, and it **reports every signal that fired**. A classifier you cannot
interrogate turns every mis-route into a shrug.

It produces:

- **task** — `chat` / `code` / `reasoning` / `extraction` / `translation` /
  `creative`. Selects which quality column of the registry applies.
- **complexity** `0..1` — from request shape and vocabulary.
- **required capabilities** — vision, tool use, JSON mode, long context,
  adaptive thinking, effort control. A hard gate, derived from the request.
- **token estimates** — input from length, output from *expected* answer length
  per task scaled by complexity. Assuming every request emits its full
  `max_tokens` would overstate cost by an order of magnitude and push every
  policy toward the cheapest model for the wrong reason.

One subtlety worth calling out: harder-tier signals are scored first, because
concrete evidence of a technical problem must be allowed to *suppress* the
cheap-tier signals. Without that ordering, `"How do I fix error 809 after the
firmware update?"` gets discounted for containing "how do I" and "update" — FAQ
phrasing wrapped around a real diagnosis, routed to the weakest model.

### 2. Gate, then score — `router/engine.py`, `router/scoring.py`

**Gate.** A model is removed, with a recorded reason, if it cannot serve the
request (missing capability, context window too small, quality far below what
the request demands) or if the policy forbids it (cost ceiling, latency ceiling,
quality floor, provider exclusion). If everything is gated out the request
**fails loudly with the reasons** rather than silently falling back to something
the caller forbade.

**Score.** Cost is dollars, latency is milliseconds, quality is a unitless
prior — they cannot be added until they share a scale. Each is min-max
normalised to `[0, 1]` across the candidate set *for this request*, where 1 is
best, then combined as a weighted sum.

Scores are therefore relative, not absolute: a `0.82` on one request and a
`0.82` on another say nothing about each other. That is deliberate — "the
cheapest option available" is the only meaningful frame for a choice between the
options available.

### 3. Explain — every response

The winner arrives with the runners-up, every rejection and its reason, the
signals that fired, and the flagship counterfactual. A router that cannot say
why it chose a model is one nobody will trust with production traffic; the
second time it makes a surprising choice, someone turns it off.

---

## The idea that makes it work: quality as *sufficiency*

The naive approach scores quality in proportion to a model's raw strength. That
makes the strongest model win every quality comparison, so the only thing that
can ever pull traffic downward is cost — a system that always wants the flagship
and settles only when squeezed.

The economically honest framing is that **a request has a quality requirement,
and exceeding it buys you very little.** So the required bar is derived
per-request from complexity (0.45 for trivial, up to 0.90 for the hardest), and
quality is scored in two parts:

- **sufficiency** (85% of the quality score) — `1.0` for any model at or above
  the bar, falling linearly to 0 as it drops `DEFICIT_TOLERANCE` below.
- **headroom** (15%) — raw strength, normalised across candidates. Small, so it
  only decides between models that are *already* sufficient.

The consequences are the two behaviours you want from one mechanism:

- On an **easy** request every model clears the bar, sufficiency ties, and cost
  picks the winner. **That is the saving.**
- On a **hard** request the weak models' sufficiency collapses and no discount
  rescues them. **That is the safety.**

The headroom term is not decoration: with it at zero weight, every adequate
model would tie on quality and cost would break the tie *even under a
quality-maximising policy*, so `quality_first` could never reach the ceiling.

### A bug this design hit, and the fix

The soft curve alone is **not enough**, and the arithmetic says so. Measured on
the shipped registry: a hard reasoning request sets the bar at 0.76, where Haiku
scores 0.58. Under `cost_saver` (weights `.78/.07/.15`) Haiku takes full marks
on *both* cost and latency, banking `0.78 + 0.07 = 0.85` before quality is even
considered — and beating a Sonnet that can actually do the job. A model scoring
**zero** on quality won the request.

So `DEFICIT_TOLERANCE` is `0.10` and it is enforced as a **hard gate in phase 1**,
not just as a score penalty. "Cannot plausibly answer this" is a capability
statement, not a preference — no weighting should be able to trade it away. The
soft curve now only operates inside that narrow band, where "a little under the
bar, discount it smoothly" is the right semantics.

`tests/test_engine.py::TestHardQualityFloor` pins this so it cannot regress.

---

## Prompt compression — `router/compression.py`

The second savings mechanism, and it **compounds** with routing rather than
overlapping it: routing picks a cheaper *rate*, compression reduces the
*quantity* billed at that rate.

Measured on a deliberately wordy prompt:

```
before: I was wondering if you could please kindly provide an explanation of
        why the deployment failed, due to the fact that the team needs to make
        a decision prior to the release. Thanks in advance.
                                                                    47 tokens

safe:   Explain why the deployment failed, because the team needs to decide
        before the release.                               21 tokens  (-55.3%)

aggr.:  Explain why deployment failed, because team needs to decide before
        release.                                          18 tokens  (-61.7%)
```

| Level | Does | Meaning |
|---|---|---|
| `off` | nothing | — |
| `safe` | drops filler phrases, substitutes wordy constructions (`due to the fact that` → `because`), dedupes verbatim repeated sentences | preserved |
| `aggressive` | also drops articles and intensifiers | nuance shifts — `very urgent` → `urgent` |

Lexical, not semantic: no model call, no network, deterministic, so it adds no
latency and cannot itself fail. The honest limit is the flip side — it removes
redundant *wording*, not redundant *ideas*. It cannot tell you paragraph three
repeats paragraph one.

Set a default with `OPTIMIZE_PROMPTS`, override per request with `optimize`, or
preview any rewrite with `POST /optimize` / `router.cli optimize` — which return
the before and after text plus **every rule that fired**, so a surprising
rewrite is traceable to the rule that did it rather than to "the compressor".

### Two invariants

**1. It never touches content where exact bytes matter.** Fenced and inline
code, URLs, Windows and POSIX paths, and filenames are extracted into
placeholders before any rewriting and restored afterwards. A compressor that
helpfully deletes `the` from inside a regex has destroyed the request to save
four tokens. If protected spans exceed 60% of the text it is a code paste, and
compression is skipped entirely.

**2. It never claims a saving it did not make.** If the rewrite is not actually
shorter, the original is returned untouched with a stated reason
(`no_token_gain`, `too_short`, `mostly_code_or_urls`, `level_off`).
`tests/test_compression.py` asserts across every level and several inputs that
the output is *never* longer than the input.

### Why compression cannot change the route

Compression runs **after** feature extraction, never before, and this is the
load-bearing detail. Filler is evidence the complexity heuristic reads: deleting
the `and`s that fired `multi_clause` would make a hard request score as an easy
one and route it to a model that cannot answer it.

So signals come from the **original** text and `est_input_tokens` comes from the
**compressed** text — the route stays safe while the cost estimate stays
accurate. `tests/test_compression_integration.py::TestRoutingIsUnaffected` pins
it: a padded hard request routes to the same model, with the same complexity and
the same quality bar, compressed or not.

### Where it actually pays

Compression only touches **input** tokens. On a short prompt with a long answer
(7 input vs 290 output in the example above) that is nearly nothing. It matters
when input dominates: retrieved context, pasted logs, long system prompts,
few-shot examples, chat history. Reach for it there, not on one-line questions.

---

## Policies — `config/policies.yaml`

A policy is the caller's intent as **(weights, constraints)**. The split
matters: weights express a preference, resolved by arithmetic; constraints
express a rule, resolved by exclusion. A latency budget that merely
down-weighted slow models would still let a slow model win if it were cheap
enough — which is not what "must answer within 6 seconds" means.

| Policy | cost / latency / quality | Hard constraints | For |
|---|---|---|---|
| `balanced` *(default)* | .40 / .15 / .45 | — | General traffic |
| `cost_saver` | .78 / .07 / .15 | `max_cost_usd: 0.05` | High volume, cost-sensitive |
| `low_latency` | .15 / .70 / .15 | `max_latency_ms: 6000` | Interactive paths |
| `quality_first` | .07 / .03 / .90 | `min_quality: 0.85` | Expensive-to-be-wrong work |
| `local_only` | .50 / .30 / .20 | `exclude_providers: [anthropic, openai]` | Data must not leave the host |

Weights are normalised, so `{cost: 2, quality: 1}` and
`{cost: 0.67, quality: 0.33}` mean the same thing.

Two deliberate design notes:

- **`quality_first` weights cost above latency.** With them reversed, a policy
  claiming to maximise quality picks `opus-5-fast` over `opus-5` — identical
  model, identical answer, twice the price. That is waste, not quality.
- **`local_only` fails rather than falls back.** No local model is enabled by
  default, so this policy raises `NoEligibleModel`. That failure *is the
  feature*: the alternative is quietly sending data to a provider the policy
  forbade.

Likewise `cost_saver` refuses a quarter-million-token request, because the
cheapest model that can hold it costs ~$0.50 — ten times the policy's own
per-request ceiling. Refusing loudly beats silently blowing the budget.

---

## Model registry — `config/models.yaml`

Nothing in `router/` hardcodes a model. Adding one, repricing one, or taking one
out of rotation is a YAML edit.

| id | Provider | $/MTok in·out | Context | Enabled |
|---|---|---|---|---|
| `haiku-4.5` | anthropic | 1.00 · 5.00 | 200K | yes |
| `sonnet-5` | anthropic | 2.00 · 10.00 | 1M | yes |
| `opus-5` | anthropic | 5.00 · 25.00 | 1M | yes |
| `opus-5-fast` | anthropic | 10.00 · 50.00 | 1M | yes |
| `fable-5` | anthropic | 10.00 · 50.00 | 1M | no |
| `local-8b` | ollama | 0 · 0 | 128K | no |
| `openai-small` | openai | *unpriced* | 128K | no |

Anthropic prices are first-party API rates. Bedrock and Vertex AI are
partner-operated with separate pricing — repoint them if you route that way.

### Three honesty notes

1. **`quality` is the one field here that is not a published number.** It is an
   operator-tunable prior: "how much do I trust this model on this kind of
   work". The defaults are ordered estimates, good enough to route sensibly and
   not a leaderboard. The honest way to set them is to measure on your own eval
   set and write the result back. Same for `ttft_ms` / `output_tokens_per_sec` —
   measure them against your own traffic and region.

2. **The OpenAI rows ship unpriced and disabled.** I will not guess a
   competitor's rate card: a wrong price does not break the router, it quietly
   corrupts every cost comparison it makes, which is worse. Fill in the real
   numbers before enabling. `tests/test_registry.py` asserts no enabled paid
   model has a zero price, so this cannot slip through.

3. **`opus-5-fast` is the same `claude-opus-5` weights** served in fast mode (up
   to ~2.5x output tokens/sec at premium pricing). Modelling it as its own
   routable row is the point of a registry: "same quality, twice the speed,
   twice the price" is exactly the trade a latency policy should be allowed to
   make and a cost policy should never make on its own.

### Capabilities are load-bearing

Note that `haiku-4.5` does **not** declare `effort_control`: `output_config.effort`
errors on Haiku 4.5. The capability gate means an effort-bearing request is never
routed there, so it cannot 400 at the provider. Same for `adaptive_thinking` —
Haiku still takes the older `budget_tokens` form, which is removed (and returns
400) on Opus 5 / Sonnet 5 / Fable 5. Declaring capabilities honestly in YAML is
what keeps that knowledge out of the engine.

---

## Measured savings

Every routing decision stores the cost of the **naive always-use-the-flagship
choice for that same request** — the most expensive *capable* model. Capability
and context gates still apply; comparing against a model that physically could
not have served the request would inflate the saving. Policy constraints
deliberately do *not* apply, because naive routing does not respect your budget
ceiling either.

Telemetry also keeps **estimated and actual apart**. The estimate drove the
decision; the actual is what the provider billed. Collapsing them would hide
exactly the drift you most want to see — an estimator that is systematically
wrong is a router making systematically bad choices. Every `/complete` response
carries an `estimate_error` block for this reason.

---

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Live dashboard |
| `GET` | `/healthz` | Mode, model counts, providers, default policy |
| `GET` | `/models?enabled_only=` | The registry as JSON |
| `GET` | `/policies` | Policies with normalised weights |
| `POST` | `/route` | **Decide and explain, without calling a model** |
| `POST` | `/route/compare` | Route the same request under every policy |
| `POST` | `/complete` | Decide, call the chosen model, report estimate vs actual |
| `POST` | `/optimize` | Compress text and show every rule that fired |
| `GET` | `/stats?recent=` | Aggregates + recent decisions |
| `DELETE` | `/stats` | Reset telemetry |

`/route` existing separately from `/complete` is the deliberate bit: a routing
decision is a valuable artefact on its own, and being able to audit routing for
free is what makes the policy weights tunable in practice.

Error shapes are distinct on purpose — `400` for a bad policy or registry,
**`422` with the full per-model rejection list** when nothing is eligible, `502`
when routing succeeded but the upstream model call did not.

```bash
curl -s localhost:8080/route -H "Content-Type: application/json" -d "{\"prompt\":\"What is the capital of France?\",\"policy\":\"cost_saver\"}"
```

---

## CLI

```bash
python -m router.cli models        # the registry
python -m router.cli policies      # the policies
python -m router.cli route "<prompt>" --policy cost_saver -v
python -m router.cli compare "<prompt>"
python -m router.cli complete "<prompt>"
python -m router.cli optimize "<prompt>" --level safe
python -m router.cli serve
```

Add `--optimize safe|aggressive|off` to `route` / `compare` / `complete` to set
compression for that one request.

`route -v` prints the decision, the runners-up, and every gated-out model with
its reason. Output is ASCII-only: a stray box-drawing character raises
`UnicodeEncodeError` under the legacy Windows code page and takes the whole
command down. `tests/test_cli.py` enforces it.

---

## Running in VS Code

1. **Open the folder** — `File > Open Folder…` → `C:\Users\2407421\AI agents\llm-router`.
   Open the folder itself, not its parent, so `.vscode/` applies.
2. **Install the Python extension** if prompted (`ms-python.python` is in
   `.vscode/extensions.json`).
3. **Select the interpreter** — `Ctrl+Shift+P` → *Python: Select Interpreter* →
   `.\.venv\Scripts\python.exe`. Already pre-set in `.vscode/settings.json`;
   confirm it shows in the status bar.
4. **Press F5** → `Router: serve (hot reload)`, then open
   <http://127.0.0.1:8090/>. Saving any `.py` file reloads the server; refresh
   the browser to see it.

Other launch configs: `Router: serve (debugger, no reload)` for reliable
breakpoints in `engine.py` / `scoring.py`, `Router: CLI compare (hard prompt)`
to step through one decision end to end, `Router: CLI route (prompt me)` to be
prompted for a prompt and policy, and `Router: pytest (whole suite)`.

Tests also appear in the Test Explorer flask icon. `Ctrl+Shift+B` → `router: serve`
runs the server as a task instead of under the debugger.

---

## Going live

Set `PROVIDER_MODE=live` in `.env` (copy from `.env.example`). Nothing about how
decisions are made changes — the engine never learns which mode it is in.

Leave `ANTHROPIC_API_KEY` unset if you have run `ant auth login`; the SDK
resolves that profile on its own, and an unset variable does not mean there are
no credentials.

The Anthropic adapter drives everything model-specific from declared
capabilities: adaptive thinking, effort, fast mode (with a drop-to-standard
retry on its separately-rate-limited 429), server-side refusal fallbacks, cache-
aware cost accounting, and streaming above 16K `max_tokens`. **It is the one
part of this project not covered by the test suite**, because it cannot be
exercised offline — which is precisely why its behaviour is driven by
declarative capabilities rather than by branching on model-name substrings.

---

## Layout

```
config/models.yaml          the registry -- prices, speeds, quality, capabilities
config/policies.yaml        policies -- weights + hard constraints
router/features.py          request analysis: task, complexity, quality bar
router/compression.py       prompt compression -- fewer tokens, same request
router/registry.py          ModelSpec + strict load-time validation
router/policy.py            weights (normalised) and constraints
router/scoring.py           multi-objective normalisation + sufficiency curve
router/engine.py            gate -> score -> explain
router/telemetry.py         aggregates + measured savings
router/runtime.py           assembled system, shared by CLI and HTTP
router/providers/           mock (default), anthropic, openai, ollama
router/service/             FastAPI app + dashboard
router/cli.py               command line
tests/                      212 tests, all offline
```

---

## Tests

```bash
.venv\Scripts\python.exe -m pytest
```

**212 tests, all passing, no key and no network.** Verified on a clean venv
(Python 3.13.15).

The suite is split deliberately. Tests on the `tiny_registry` fixture pin the
scoring arithmetic with hand-computable numbers and must not move when the real
registry is edited. Tests on the real `config/` files are also tests of the
shipped rate card and policies — if someone reprices a model badly enough to
invert a routing decision, or duplicates a policy so it stops being a real
choice, the suite notices.

---

## Not built

Scoped out of this iteration, and absent rather than half-present:

- **Benchmark / eval harness** — replaying a labelled query set through
  competing strategies (always-Opus, always-Haiku, random, this router). The
  per-request flagship counterfactual gives you the cost half of this already;
  the quality half needs a graded eval set.
- **Semantic cache** — de-duplicating re-worded repeat queries before routing.
  Compounds with both routing and compression rather than overlapping them.
- **Fallback chain** — automatic failover to the next-best candidate on error,
  rate limit, or timeout. The engine already computes the ranked runners-up, so
  the data this needs is present; only the retry loop is missing.

## Known limits

- **Token counts are character-length estimates.** For Anthropic traffic the
  accurate path is `client.messages.count_tokens`; the seam is marked in
  `features.estimate_tokens`. The estimate is good enough to pick a model, not
  to bill anyone.
- **Telemetry is in-process and in-memory** — a ring buffer, lost on restart.
  Fine for one service and a live dashboard; swap in Redis behind
  `Telemetry.record` / `.snapshot` if you need it to survive.
- **Quality priors are estimates, not measurements** (see above). This is the
  single biggest thing to replace with real data before trusting the router with
  production traffic.
- **Compression is lexical, not semantic.** It removes redundant wording from a
  fixed rule table; it cannot detect that two paragraphs say the same thing, and
  it will not help a prompt that is verbose in *structure* rather than in
  phrasing. It also only touches input tokens — see
  [Where it actually pays](#where-it-actually-pays).
- **Latency is modelled** as `ttft + output_tokens / throughput`. Input length
  does affect real latency, but far less than output length, and folding in a
  guess would add noise without changing the ordering it is used for.
