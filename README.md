# Neutron

Personal multi-market quantitative research and trading system.

Design, rationale and roadmap live in **[MASTER_PLAN.md](MASTER_PLAN.md)**. This file is only how to run it.

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
docker compose up -d postgres
```

Postgres listens on **127.0.0.1:5433** (not 5432 — that port is commonly taken).
Use `127.0.0.1`, never `localhost`: on Windows `localhost` resolves to `::1`
first while Docker publishes IPv4 only, which makes connections hang rather
than fail.

The schema in `db/migrations/` is applied automatically on first container
start. To reapply from scratch: `docker compose down -v; docker compose up -d postgres`.

---

## Daily commands

```powershell
# Ingest NSE sessions. Sessions already in the panel are skipped, so this is
# safe to re-run and safe to interrupt — a multi-year backfill resumes for free.
.\.venv\Scripts\python.exe -m apps.cli.ingest_nse --start 2019-01-01

# Backtest the ingested panel (dividends downloaded by default)
.\.venv\Scripts\python.exe -m apps.cli.backtest --strategy momentum --top 30

# The validation gauntlet. Expect rejection — that is the system working.
.\.venv\Scripts\python.exe -m apps.cli.validate --top 30

# One paper trading cycle. Run it once per session, after the ingest.
.\.venv\Scripts\python.exe -m apps.cli.paper --top 30

# Backtest + gauntlet as one self-contained HTML file you can keep
.\.venv\Scripts\python.exe -m apps.cli.report --top 30 --out reports\momentum.html

# New here? The research loop, explained end to end
.\.venv\Scripts\python.exe -m apps.cli.tutorial
.\.venv\Scripts\python.exe -m apps.cli.tutorial --principles
# ...or Guide in the console

# Factor lab — score a signal against forward returns in about a second
.\.venv\Scripts\python.exe -m apps.cli.factor momentum_12_1
.\.venv\Scripts\python.exe -m apps.cli.factor --all

# Combine signals into one composite, and check they are not duplicates
.\.venv\Scripts\python.exe -m apps.cli.factor --overlap
.\.venv\Scripts\python.exe -m apps.cli.factor --combine momentum_12_1,volatility_60

# Screen the whole universe — which names, not what is this name
.\.venv\Scripts\python.exe -m apps.cli.screen --sort momentum --limit 20
.\.venv\Scripts\python.exe -m apps.cli.screen --stationary-only

# Analytics terminal — one name, fully decomposed
.\.venv\Scripts\python.exe -m apps.cli.terminal RELIANCE

# ...or a cross-section: correlation, clusters, effective bets, HRP/ERC weights
.\.venv\Scripts\python.exe -m apps.cli.terminal RELIANCE TCS INFY HDFCBANK --sessions 750

# Data quality report; exits non-zero on any CRITICAL finding
.\.venv\Scripts\python.exe -m apps.cli.quality

# The full enforcement stack (MASTER_PLAN §14.8)
.\.venv\Scripts\python.exe -m ruff check .        # lint, complexity, dead code
.\.venv\Scripts\python.exe -m ruff format .       # format
.\.venv\Scripts\python.exe -m mypy core data quant engine trading ops   # types
.\.venv\Scripts\lint-imports.exe                  # architecture boundaries (§3.2)
.\.venv\Scripts\python.exe -m tools.lints         # project AST lints (§14.8)
.\.venv\Scripts\python.exe -m pytest -q           # tests

# Or all of it at once
.\check.ps1
```

---

## Layout

| Path | Role |
|---|---|
| `core/` | Shared kernel: clocks, instruments, calendars, events. Depends on nothing. |
| `data/` | Feeds, Parquet lake, quality checks, point-in-time universes. |
| `quant/` | Mathematics, analytics, strategies. **Never imports `trading/`.** |
| `engine/` | Backtester, cost models, validation gauntlet, experiment registry. |
| `trading/` | Portfolio, risk, paper, execution, reconciliation. |
| `ai/` | The evening AI check. No import path to `trading/` or secrets. |
| `apps/` | `cli/` commands, `report/` static HTML research reports, `api/` FastAPI, `web/` React console. |
| `db/migrations/` | Schema. The research protocol is enforced here, not in app code. |
| `tools/lints/` | The five custom AST lints. |

Boundaries between these are enforced by `import-linter` and fail CI. They are
not conventions — see `.importlinter` for why each one exists.

---

## Three things that will bite you if you forget them

**1. There is no way to read "all bars".** The only read path is
`store.view(instrument, timeframe, as_of=decision_time)`, which filters on
`receive_time <= as_of`. This makes look-ahead bias structurally impossible
rather than something you test for. A lint rejects `.view()` without `as_of`.

**2. Float for statistics, Decimal for money.** If a broker could disagree with
you about a number, it is `Decimal`. A lint rejects `float` anywhere under
`trading/portfolio`, `trading/execution`, `trading/reconcile` or `engine/costs`.
The same modules, plus `engine/accounting.py` and `engine/backtest/sizing.py`,
carry a 100% coverage gate in CI.

**3. `receive_time` is never a copy of `event_time`.** Every loader stamps a
real publication lag. If they were equal, a strategy could act on a bar's close
at the instant of that close, which no live system can do.

**4. A held name that stops trading keeps its last traded mark.** Suspensions,
renames and delistings happen mid-backtest. Valuing such a position at cost
basis instead silently erases its unrealised P&L from the equity curve — an
error that produces a plausible curve rather than an exception.

---

## Status

| Milestone | Machinery | Gate |
|---|---|---|
| M1 — foundation, enforcement, core domain, NSE data | ✅ | ✅ met |
| M2 — point-in-time data, corporate actions, universes | ✅ | ✅ met (1,871 continuous NSE sessions, 2019→2026) |
| M3–M4 — backtester, cost engine, accounting | ✅ | ✅ met (all four) |
| M5 — math library, DSR/PBO, 12-check gauntlet | ✅ | ✅ met |
| M6–M7 — strategy families, hypothesis registry | ✅ | ⏳ needs your research |
| M8 — risk engine, ladder, kill switch, allocation | ✅ | ✅ met |
| M9–M10 — paper trading, reconciliation, ops console | ✅ | ⏳ needs 6 weeks of calendar |
| M11 — live readiness, Kite adapter, runbooks | ✅ | ⏳ needs attestation |
| M11+ — Tauri desktop shell | ✅ | — |

**Machinery** means the code exists, is tested and passes every check.
**Gate** is the plan's own acceptance criterion, and three of them cannot be met
by writing code:

- **M6–M7** wants 15 hypotheses tested with ≥90% rejected. That is research,
  and it needs economic mechanisms you actually believe.
- **M9** wants 6+ weeks of continuous paper trading. Calendar time. The loop
  itself is built and runs free: see `ops/deploy/github_actions_paper.yml` for
  the scheduled job, one cycle per session.
- **M11** wants human attestations — legal advice, tax position, tested kill
  switch. Run `python -m apps.cli.readiness` to see the list.

### Running the console

**[RUNNING.md](RUNNING.md) is the full runbook** — every command, and what to do
when one of them does not work.

```powershell
.\dev.ps1               # API on :8000 and console on :5173, both reloading
.\dev.ps1 -ApiOnly      # API alone, for endpoint or CLI work
.\dev.ps1 -Port 8010    # when something else already holds 8000
```

Both halves reload on save: uvicorn restarts the API when a source package
changes, and Vite hot-reloads the console. The watch list is the source
packages only — `lake/` holds thousands of Parquet files that an evening ingest
rewrites, and watching it would restart the API mid-request.

The script resolves the port once and hands the same number to both processes.
Getting that wrong is the failure worth avoiding: the console loads normally
and every screen is empty, because its proxy is pointing at a port with nothing
behind it — which reads as a data problem rather than a configuration one. It
also refuses to start when the port is already held, and names the process
holding it, since a stale server from an earlier session presents as edits that
appear to do nothing.

### What is where

| Screen | Answers |
|---|---|
| Today | Is everything all right, what needs you, and what the algorithm picked tonight |
| Markets | Charts and a watchlist, with live prices while the exchange is open |
| Research | One security in depth, what the algorithm would do with it and why, screener, pairs, sectors, registered questions, factors, backtests, risk model |
| Paper account | The orders the algorithm wants next, and what the simulated books hold, traded, owe in tax, and how far they are from their backtest |
| Live trading | Order ticket with its risk check, the broker's book, and what fills cost |
| System | Evening run, data feeds, readiness and sign-offs, risk limits and live-trading locks |
| Guide | The research loop, and every screen with a link |

**Following one share from question to answer.** Research, Security describes it.
Research, Decision says whether the algorithm would hold it, which rule
decided, what could stop an order, and whether anything has shown that the
algorithm works. Paper account, Next orders lists what it wants bought and
sold, for the paper account or for an amount of cash you type in. Neither
screen can place an order.

**The AI check.** After the paper account has traded, the evening run asks Claude
to search the news on each share the algorithm picked and answer "no objection",
"careful" or "avoid", with a reason and a source. A separate simulated account
trades the same picks without the ones marked "avoid", so the record will show
whether the objections help. That is all it can do: it cannot add a share, size
one, sell one or reach a broker. It has not been shown to improve anything yet.

**Live prices are for looking at.** They come from Yahoo, usually a few seconds
after the trade, and every one is shown with its age. The algorithm decides
once a day on closing prices and never sees them.

**Stop trading** is on every screen. It takes the word KILL and a reason. There
is no release button: releasing is a command, with a name and what was fixed.

```powershell
.\.venv\Scripts\python.exe -m apps.cli.release_stop --operator NAME --reason "what was fixed"
```

### Console API authentication

The API is unauthenticated on loopback for *reads* and refuses *mutations*
until you configure a token:

```powershell
# generate one, put it in .env, restart both servers
NEUTRON_API_TOKEN=<64 hex chars>

# the console's proxy reads the same line, so there is nothing else to set
```

**Unset**: analytics and screens work; `/kill` and `/kill/release` return 503.
An install that was never configured cannot release a halt, which is the
fail-safe direction — engaging a halt is recoverable, releasing one is not.

**Set**: required on every endpoint, reads included. The dev-server proxy
injects it so the token never reaches browser JavaScript.

**Required before this API binds to anything but 127.0.0.1.**

### Nothing here trades

`NEUTRON_LIVE_ENABLED` defaults to `false`. Four independent guards stand between
this code and a real order (see `trading/execution/kite.py`), and
`core.secrets.load_broker_credentials` refuses to load a broker key unless
**both** `env=live` and `live_enabled=true`.

```powershell
python -m apps.cli.readiness   # the PDF §40 checklist, executable
```

## License

**[PolyForm Noncommercial 1.0.0](LICENSE)** — source-available, not open source.

Read it, run it, learn from it, modify it, publish your changes. Use it for
study, a hobby, a dissertation, a charity, a university. **Do not sell it, and
do not use it commercially.** Trading your own money with it is a personal use
and is fine; charging anyone for it, hosting it as a paid service, or building
it into a product is not.

That last requirement is why this is not an OSI-approved license and cannot be.
Free redistribution *including sale* is part of the Open Source Definition, so
every OSI license permits selling — MIT and Apache openly, and the copyleft ones
too. AGPL does not prohibit sale; it only forces a seller to publish their
changes. "Nobody may sell this" and "open source" are mutually exclusive, and
the honest thing is to say which one this is.

### Third-party licenses

Every dependency was audited (MASTER_PLAN §13). All are permissive — MIT, BSD,
Apache-2.0, ISC, NCSA — with one exception worth naming:

**`psycopg` is LGPL-3.0-only.** It is imported as a library and never modified
or statically linked, which is the case the LGPL explicitly permits, so it
places no obligation on this project's license. Modifying psycopg itself and
distributing the result would carry LGPL obligations on *those changes*; nothing
here does that.

### No warranty, and this is not financial advice

This is research software that places orders. It comes as is, with no warranty
of any kind, and the author is not liable for any damages arising from its use —
including money lost trading with it.

Nothing in this repository is financial advice or a recommendation. The
strategies here are hypotheses, most of which have been rejected on purpose: the
register holds eleven rejections against a handful of open questions, and the
gauntlet exists to argue against results rather than for them. Anyone pointing
real capital at any of it is making their own decision and bearing their own
risk.
