# SkillSync — Smart Workforce Intelligence System

SkillSync is a **dual-engine AI-powered workforce intelligence platform** for automated performance assessment. It combines community behavioral signals with enterprise task data to build a unified, continuously learning reputation score per individual — without storing raw message content.

Two engines feed into a shared ML pipeline:

1. **Community Engine** — A Discord bot that collects behavioral signals (messages, moderation, presence, voice)
2. **Work Engine** — A Jira connector that syncs enterprise task data

The **Workspace** (private company dashboard) is where everything comes together: admins manage workers, assign tasks, review ML-generated insights, and issue corrections that retrain the model.

Built as a final-year academic project.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                     INPUT LAYER                                   │
│                                                                   │
│  ┌─────────────────────┐    ┌──────────────────────────────────┐  │
│  │   COMMUNITY ENGINE  │    │         WORK ENGINE              │  │
│  │   (Discord Bot)     │    │   (Jira / Task Integration)      │  │
│  │                     │    │                                  │  │
│  │ • Message activity  │    │ • Task assignment tracking       │  │
│  │ • Moderation events │    │ • Deadline compliance            │  │
│  │ • Presence / voice  │    │ • Completion scoring             │  │
│  │ • Engagement rates  │    │ • Problem-solving bonuses        │  │
│  └──────────┬──────────┘    └──────────────┬───────────────────┘  │
└─────────────┼──────────────────────────────┼──────────────────────┘
              │                              │
              ▼                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                      EMBEDDING LAYER                              │
│       (Buffered batch processing — bot_core / work_engine)        │
│    Raw events → numerical feature vectors (32-dim / 15-dim)      │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                      ML PIPELINE (9 modules)                      │
│                                                                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │ Anomaly  │  │ Burnout  │  │Forecast  │  │Score Corrector   │  │
│  │Detection │  │(7-signal)│  │(Residual)│  │(4-dim OOF Ridge) │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────────┬─────────┘  │
│       │             │             │                  │            │
│  ┌────┴─────────────┴─────────────┴──────────────────┴─────────┐  │
│  │ Federated Fade (SGDClassifier FedAvg) + Graph ML + Unaddr.  │  │
│  └─────────────────────────────────────────────────────────────┘  │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                      OUTPUT LAYER                                 │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │                     WORKSPACE                             │    │
│  │            (Private Company Dashboard)                    │    │
│  │                                                           │    │
│  │  Workers & IDs  │  Tasks & Review  │  Scoring & Overrides │    │
│  │  Team Health    │  Leaderboard     │  Settings / Jira     │    │
│  └──────────────────────────────────────────────────────────┘    │
│                             │                                     │
│                             ▼                                     │
│              Admin Correction → ML Retrain (closed-loop)          │
└──────────────────────────────────────────────────────────────────┘
```

The system works as a **closed loop**:

1. **Data is collected** — The Community Engine and Work Engine continuously feed behavioral and task data into the database
2. **ML models train** — 9 ML modules (anomaly detection, 7-signal burnout risk, residual activity forecast, de-leaked score correction, federated 7-day fade, growth prediction, work anomaly, unaddressed risk, and interaction graph ML) train on accumulated lifetime and daily metadata
3. **Insights are surfaced** — The Workspace displays scores, anomalies, forecasts, and health indicators to admins
4. **Admins review and correct** — Every ML decision is reviewable. Corrections are stored as labeled training examples
5. **Models improve** — A retrain cycle incorporates admin corrections, making the system more accurate over time

---

## Deployment Status

SkillSync is deployed and actively collecting data:

| Server | Members | Purpose |
|---|---|---|
| Main production server (SunRayBee) | ~13,700 | Community activity, moderation, messages |
| Secondary server (Rope Agency) | ~40 | Secondary server |
| Additional server (Rope Agency) | ~10 | Additional server |
| Test guild (See i Dih) | ~20 | Development & integration testing |

**Data collected:** 188,000+ `MessageRecord` rows, 4,400+ `BehaviorMetricDaily` rollups, 19,900+ `PingEvent` records, and 780+ `UserBehaviorState` profiles across production guilds

**ML Pipeline Status:**
- Anomaly detection: 409 user baselines, quantile-calibrated Isolation Forest trained (32-dim + lifetime baselines)
- Burnout scoring: 7-signal macro-normalized composite with admin validation
- Forecast: 4 guilds trained (residual Random Forest), daily + hourly v2 accuracy metrics
- Score corrector: De-leaked 4-dim OOF Ridge + Logistic Regression trained on admin correction history
- Federated learning: 186 completed rounds (`7d_member_activity_fade` via warm-started `SGDClassifier` FedAvg)
- Interaction graph ML: Edge-fade Logistic Regression, structural roles, and cross-guild pair priors

---

## The Workspace (Primary Interface)

The Workspace is the heart of SkillSync — a private, auth-protected dashboard where organizations manage their workforce intelligence. It is completely separate from Discord OAuth; organizations register with email/password and get their own isolated environment.

### Key Pages

| Route | Page | Description |
|---|---|---|
| `/workspace/register` | Register | Create a new organisation (admin account) |
| `/workspace/login` | Login | Email/password auth with rate limiting (5 attempts / 15 min) |
| `/workspace/` | Dashboard | Worker counts, task stats, recent points, health snapshot |
| `/workspace/workers` | Workers | Browse all workers linked to Discord + Jira identities |
| `/workspace/workers/<id>` | Worker Detail | Full profile, points history, activity graph, flagged anomalies |
| `/workspace/workers/<id>/summary` | Summary | Auto-generated 30-day performance report |
| `/workspace/leaderboard` | Leaderboard | Points ranking (7d / 30d / all-time) |
| `/workspace/team-health` | Team Health | Traffic-light health indicators per worker (ML-driven) |
| `/workspace/tasks/create` | Create Task | Assign tasks with due dates and point values |
| `/workspace/work/review` | Review Work | Confirm or correct auto-judged ScoreLog entries |
| `/workspace/identities` | Identities | Link Discord users ↔ worker profiles (bridges both engines) |
| `/workspace/overrides` | Overrides | View ML-flagged anomalies / burnout risks and issue corrections |
| `/workspace/members` | Members | Invite, role-manage, and remove org members |
| `/workspace/settings` | Settings | Org config, Jira integration, Slack webhook, privacy flags |

### Auth Model

- Three roles: **admin** (full control), **hr** (review + correct), **member** (read-only)
- Login rate-limited: 5 attempts / 15 min per email
- Sessions isolated per organisation — no cross-org data leakage
- CSRF protection on all mutation endpoints

---

## The Community Engine (Discord Bot)

The Community Engine is **not a standalone moderation bot** — it is a data source that feeds behavioral signals into the ML pipeline. Its sole purpose is to collect the raw signals that the workspace uses to generate intelligence.

### What It Captures

| Data Point | What's Stored | What's NOT Stored |
|---|---|---|
| Messages | Count, length, channel, timestamp | Raw message content |
| Moderation | Ban/kick/timeout/warn actions | Reason text |
| Presence | Online/offline transitions | IP / device info |
| Voice | Session start, duration | Audio content |
| Roles | Role changes, member joins/leaves | N/A |

### Profiling & Consent

The pairwise interaction layer (interaction graph, responsiveness, member
patterns) is profiling — it is governed by an explicit consent model:

- **Opt-out**: a member is profiled by default (`consent_optin` NULL or true
  counts as opted in — existing graphs stay intact). `/optout` removes a
  member from all profiling; `/optin` puts them back. Consent is per server
  and self-service.
- **What opt-out means**: their pings are dropped at ingest (never stored in
  `ping_events`/`message_refs`), they are excluded from pair scores, the
  interaction graph, user behavior metrics, and voice-only bonds. Their
  lifetime state, pair history, and per-member rollups are erased; guild-day
  totals are rebuilt without their retained numeric contributions.
- **Member leave**: leaving schedules derived-state erasure after
  `LEAVE_ERASURE_GRACE_DAYS` (default 30; 0 = erase immediately; -1 = never).
  A `join` before the grace expires cancels it. Once the grace passes, the
  member's lifetime state, pair history, and per-member rollups are erased by
  the daily behavior-metrics job; guild-day totals are rebuilt without them.
- **What is captured (metadata only, never text)**: directed 1:1 pings,
  content-free message pointers, voice session durations, presence
  transitions, moderation actions.
- **Retention horizons** (purged every 6h and on bot start): messages 180d
  (env `MESSAGE_RETENTION_DAYS`), pings 90d (`PING_RETENTION_DAYS`),
  message refs 35d (`MESSAGE_REF_RETENTION_DAYS`), voice sessions and join
  events 180d (`VOICE_RETENTION_DAYS` / `JOIN_EVENT_RETENTION_DAYS`).
- **Lifetime behavior state** is updated from daily metadata before cleanup;
  EWMA fields use `LIFETIME_EWMA_HALF_LIFE_DAYS` (default 30).
- **Corrector v2**: the score-corrector model was rebuilt without target-
  leaking features (4-dim OOF version 2). Delete `ml/models/score_corrector.joblib`
  to force an immediate retrain; otherwise the next training cycle replaces
  it cleanly.

### How It Works

1. **Event listeners** in `bot_core/` capture Discord events in real time
2. **Buffered flush** — events are collected in-memory for 30 seconds, then batch-sent to the observer API
3. **Metadata-first** — only counts, rates, and timestamps are persisted
4. **Privacy filters** — messages from private channels and known bot accounts are excluded
5. **14 background tasks** run on intervals: buffer flush (30s), ping resolution (5m), pair scores (30m), ML forecast (6h), cleanup (6h), Jira poll (1h), daily behavior rollup & DB backup (24h), health digest (168h)

### Bot Commands

The bot supports prefix commands for server management:

| Command | Description | Permission |
|---|---|---|
| `!ss prefix add/remove/list` | Custom prefix management | Admin |
| `!ss ban/kick/timeout/warn/purge` | Moderation actions | Moderate members |
| `!ss scan` | Full guild scan (roles, channels, members) | Admin |
| `!ss inrole @role` | List members with a specific role | Moderate members |
| `!ss avatar @user` | Show user's avatar | Everyone |

---

## The Work Engine (Jira Integration)

The Work Engine connects to Jira to synchronize enterprise task data into the workspace.

- **SSRF-safe URL validation** on all Jira endpoints (blocks private IPs, loopback, metadata endpoints)
- **API tokens encrypted at rest** using Fernet symmetric encryption (graceful fallback if key not set)
- **Per-organisation configuration** via Workspace Settings page
- **Auto-creates worker identities** from Jira account IDs
- **Priority-based scoring** with deadline compliance tracking

---

## ML Pipeline

Nine machine-learning modules trained on durable community lifetime/daily metadata and enterprise task signals:

| Module | Model | Window | What It Does |
|---|---|---|---|
| **Anomaly Detection** | Isolation Forest (quantile-calibrated) | 30d + lifetime baseline | Flags behavioral outliers (32-dim profile + baseline deviation) |
| **Burnout Risk** | 7 weighted signals | 90d baseline + 7d drift | Composite burnout score (0-100) with bounded feedback weights |
| **Activity Forecast** | Residual Random Forest + hourly profile | Calendar-day + all-time eval | Predicts daily message volume + 24h hourly distribution |
| **Score Corrector** | 4-dim OOF Ridge + LogisticRegression | All admin history | De-leaked prediction of score adjustments from past admin overrides |
| **Federated Learning** | `SGDClassifier` (sqrt-capped FedAvg) | Lifetime daily snapshots | Warm-started cross-guild 7-day member activity fade classification |
| **Growth Prediction** | Random Forest | Calendar-day series | 7-day join/leave forecast and anomalous growth detection |
| **Work Anomaly** | Isolation Forest (per-org) | 30d + community priors | Work behavior anomalies (15-dim with consent-gated community priors) |
| **Unaddressed Risk** | LogisticRegression (`TimeSeriesSplit`) | 90d pings | Scores ping likelihood of going unaddressed (`unaddressed_rate`, 10-dim) |
| **Interaction Graph ML** | LogisticRegression + Graph Taxonomy | `PairLifetime` + history | Edge-fade probability, structural roles (`Hub`/`Bridge`/etc.), and cross-guild priors |

### Accuracy & Honest Reporting

- **Daily volume accuracy**: Uses absolute error with `max(actual * 0.15, 25)` tolerance
- **Hourly accuracy**: Per-hour comparison with `max(actual_hour * 0.25, 10)` tolerance
- **v2 logging only**: Legacy v1 logs (which stored daily totals in hourly rows) are excluded from metrics
- **Sample counts**: All accuracy metrics display their sample size alongside the percentage
- **No page-created logs**: Guild page views read forecasts without writing new PredictionLog rows

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.14, Flask 3.1 |
| Database | PostgreSQL (production), SQLite (dev / tests) |
| ORM | SQLAlchemy 2.0 + Alembic migrations |
| ML / AI | scikit-learn (Random Forest, Isolation Forest, Ridge, Logistic Regression) |
| Discord Bot | discord.py 2.7 |
| Auth | Discord OAuth2 + workspace email/password (bcrypt + rate-limited) |
| Encryption | Fernet (cryptography) for Jira API tokens |
| Frontend | Jinja2 templates + Chart.js + vanilla CSS |
| Task Integration | Jira REST API + custom webhook receiver |
| Notifications | Slack webhook (9 notification types) |
| Deployment | Local server / Docker-ready |

---

## Folder Structure

```
SkillSync/
├── app.py                 Flask app factory + blueprint registration + security headers
├── bot.py                 Discord bot instance + event handlers
├── bot_commands.py        Prefix / slash bot commands (moderation, utility)
├── config.py              Configuration (reads from .env)
├── database.py            SQLAlchemy models (41 tables) + Fernet encrypt/decrypt helpers
├── scoring.py             Core scoring logic (community + work)
├── interactions.py        Pairwise ping resolution & NPMI/unaddressed_rate computation
├── behavior_metrics.py    Daily behavior & guild metrics rollups + leave/opt-out erasure
├── lifetime/              Durable UserBehaviorState, PairLifetime EWMA, consent privacy
├── requirements.txt       Python dependencies
│
├── run_dashboard.py       Entry: start Flask dev server
├── run_bot.py             Entry: start Discord bot
├── start_services.py      Combined launcher (Flask + bot + ngrok)
├── scripts/               Helper scripts (migrate, ngrok watchdog)
├── archive/               Legacy launchers
│
├── routes/                Flask blueprints
│   ├── workspace.py       Primary interface — 28 routes (20+ workspace pages)
│   ├── observer.py        Bot-facing endpoints + ML control (~60 routes)
│   ├── dashboard.py       Main guild dashboard, interaction graph, responsiveness
│   ├── work.py            Work engine API
│   ├── api.py             Public API (workers, tasks, leaderboard, corrections)
│   ├── auth.py            Discord OAuth2 login
│   ├── community.py       Community event logging
│   └── security.py        CSRF, auth decorators, guild/worker scope helpers
│
├── bot_core/              Discord bot internals
│   ├── api_client.py      HTTP client → Flask observer endpoints
│   ├── config.py          Bot config (intents, token, buffer & retention defaults)
│   ├── events_messages.py on_message handler
│   ├── events_moderation.py  Ban/unban/update events
│   ├── events_presence.py Presence / join / voice events
│   ├── events_ready.py    on_ready + on_guild_join + 14 background task loops
│   ├── heartbeat.py       Periodic health-check loop
│   ├── logging.py         Bot-side logging
│   ├── parsers.py         Mod bot embed parsing, AutoMod alert parsing
│   ├── ping_detect.py     Transient requires_response detection & 1:1 ping extraction
│   ├── privacy.py         Metadata-first filtering rules
│   ├── scanner.py         Per-guild scan (roles, channels, members, AutoMod)
│   ├── state.py           In-memory caches, buffers, prefix cache
│   └── tasks.py           14 background scheduled tasks
│
├── work_engine/           Jira integration
│   ├── connector_jira.py  Jira API client (SSRF-safe, Fernet-decrypted tokens)
│   ├── scoring.py         Task scoring (priority multipliers, auto-miss penalty)
│   └── webhook.py         Generic webhook payload parser
│
├── ml/                    Machine learning modules
│   ├── engine.py          Orchestrator: train_all, model status, health, drift detection
│   ├── anomaly.py         Quantile-calibrated Isolation Forest anomaly detection
│   ├── burnout.py         7-signal weighted burnout scoring with feedback calibration
│   ├── forecast.py        Residual Random Forest daily + hourly prediction
│   ├── corrector.py       De-leaked 4-dim OOF Ridge + LogisticRegression corrector
│   ├── federated.py       Warm-started SGDClassifier sqrt-capped FedAvg (7d fade)
│   ├── graph_ml.py        Interaction graph edge-fade ML, roles & cross-guild priors
│   ├── growth.py          Calendar-day join/leave prediction + anomalous growth detection
│   ├── unaddressed.py     TimeSeriesSplit LogisticRegression unaddressed-ping risk
│   ├── features.py        32-dim user features, calendar series, lifetime priors
│   ├── work_anomaly.py    Per-org work behavior anomaly detection
│   └── work_features.py   15-dim feature extraction from Task + ScoreLog + consent priors
│
├── services/              Utility services
│   └── slack.py           9 notification types (Slack webhook)
│
├── templates/             Jinja2 HTML templates
│   ├── workspace_*.html   13+ workspace pages
│   ├── dashboard.html     Main guild dashboard
│   ├── guild.html         Guild detail + forecast chart
│   ├── landing.html       Landing page
│   ├── worker.html        Worker detail page
│   └── base.html          Base layout template
│
├── static/                CSS, Chart.js bundle, fonts
├── migrations/            Alembic database migration scripts
├── tests/                 Pytest test suite (12 test files + isolated conftest)
│   ├── conftest.py        Isolated SQLite test DB, tmp ML artifacts, and bot logging guard
│   ├── test_forecast.py   Forecast accuracy, SSRF, legacy filtering
│   ├── test_interactions.py  Ping resolver, NPMI affinity, unaddressed_rate scorer
│   ├── test_lifetime.py   UserBehaviorState, PairLifetime EWMA, opt-out/leave erasure
│   ├── test_phase2_ml.py  Lifetime-wired ML pipeline & interaction graph ML
│   ├── test_observer_and_bot.py  Observer endpoint behavior
│   ├── test_security_and_routes.py  Auth, CSRF, rate limiting
│   └── route_check.py     Route health scanner
│
├── docs/                  Documentation
│   ├── architecture.md    System architecture deep-dive
│   └── screenshots/       Dashboard screenshots
│
├── .env.example           Environment variable template (no real secrets)
├── .gitignore
└── README.md
```

---

## Local Setup

### Prerequisites

- Python 3.14+
- PostgreSQL (optional — SQLite works for development)
- Discord bot token ([Discord Developer Portal](https://discord.com/developers/applications))
- (Optional) Jira instance for Work Engine testing
- (Optional) ngrok for Discord → Flask tunneling

### Quick Start

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your settings (minimal: SECRET_KEY + DATABASE_URL)

# 4. Run the dashboard
python run_dashboard.py

# 5. Open http://localhost:5000
# Register an organisation at /workspace/register to get started
```

### Running the Bot

```bash
# Set DISCORD_TOKEN in .env, then:
python run_bot.py
```

### Combined Launcher (Windows)

```bash
python start_services.py    # Starts Flask + bot + ngrok as detached processes
```

### Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `SECRET_KEY` | ✅ | — | Flask session key. Generate: `python -c "import secrets; print(secrets.token_hex(32))"` |
| `DATABASE_URL` | ✅ | `sqlite:///skillsync.db` | PostgreSQL for production |
| `DISCORD_TOKEN` | For bot | — | Discord bot token |
| `DISCORD_CLIENT_ID` | For OAuth | — | Discord OAuth2 client ID |
| `DISCORD_CLIENT_SECRET` | For OAuth | — | Discord OAuth2 client secret |
| `API_KEY` | For bot | — | Shared secret for bot→Flask API calls |
| `JIRA_ENCRYPTION_KEY` | Optional | — | Fernet key. Generate: `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"` |
| `SLACK_WEBHOOK_URL` | Optional | — | Slack incoming webhook URL |
| `FLASK_ENV` | Optional | `production` | Set to `development` for debug mode |
| `SESSION_COOKIE_SECURE` | Optional | `False` | Set `True` for HTTPS |

---

## Running Tests

```bash
# Run full suite (isolated ML paths & SQLite test DB)
python -m pytest tests/

# Run forecast tests only
python -m pytest tests/test_forecast.py -v
```

---

## Scripts Reference

| Command | What it does |
|---|---|
| `python run_dashboard.py` | Start Flask dashboard on :5000 |
| `python run_bot.py` | Start Discord bot |
| `python app.py` | Legacy — same as run_dashboard.py |
| `python bot.py` | Legacy — same as run_bot.py |
| `python start_services.py` | Launch dashboard + bot + ngrok (detached Windows) |
| `start.bat` | Windows batch — starts all 3 in background windows |
| `stop.bat` | Kills all SkillSync processes |
| `python -m pytest tests/` | Run test suite |

---

## Privacy & Ethics

- **Metadata-first**: Raw Discord message content is never stored. Only counts, rates, and timestamps are recorded.
- **Federated learning**: Raw company data never leaves the internal network. Only anonymized behavioral patterns contribute to the global model.
- **Admin-in-the-loop**: Every automated decision is reviewable and overridable by human administrators. Corrections retrain the model.
- **Token encryption**: Jira API tokens are encrypted at rest using Fernet symmetric encryption. Graceful fallback if key not configured.
- **SSRF protection**: All outbound HTTP requests validate URLs against private IP ranges.
- **Rate limiting**: API endpoints (observer, work engine) are rate-limited per key (300/60s and 200/60s).
- **Academic prototype**: ML scoring outputs are illustrative. Do not use for real personnel decisions without thorough validation.

---

## Limitations

- **Blueprint prefix collision**: `api_bp`, `community_bp`, `observer_bp`, and `work_bp` all register on `/api`. Works currently but is fragile.
- **Single-process rate limiter**: In-memory `defaultdict(list)` — does not work across multiple workers.
- **SQLite lock issues in tests**: All database operations for a test must be inside a single `app.app_context()` block. ML model artifacts and bot logs are isolated to temporary directories in `tests/conftest.py`.
- **Forecast accuracy (v2)**: Based on accumulated resolved runs; accuracy stabilizes as daily runs accumulate.
- **Cross-user vs longitudinal anomaly detection**: `anomaly.py` scores cross-user outliers against the guild population, while `UserBehaviorBaseline` + `UserBehaviorState` EWMA + `burnout.py` (`pattern_drift`) capture per-user longitudinal change.

---

## References

1. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
2. McMahan, B., et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *Proceedings of AISTATS*.
3. Discord Developer Documentation. https://discord.com/developers/docs
4. PostgreSQL Global Development Group. (2024). *PostgreSQL Documentation*. https://www.postgresql.org/docs/
5. Flask Documentation. https://flask.palletsprojects.com/
6. Scikit-learn: Machine Learning in Python. Pedregosa et al., *JMLR* 12, pp. 2825–2830, 2011.

---
