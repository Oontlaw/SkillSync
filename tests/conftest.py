import os
import tempfile

import pytest

# Use a simple path under project root to avoid Windows \\?\ long-path prefix
TEST_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.db")
# Ensure forward slashes for SQLite URI on Windows
TEST_DB_URI = TEST_DB.replace("\\", "/")
os.environ.setdefault("SECRET_KEY", "test-secret-key")
os.environ.setdefault("API_KEY", "test-api-key")
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_URI}"
os.environ["FLASK_ENV"] = "testing"
os.environ["FLASK_SKIP_MIGRATIONS"] = "1"

from app import app as flask_app
from database import db


@pytest.fixture(autouse=True)
def isolate_ml_and_logging(tmp_path, monkeypatch):
    """Redirect ML artifact paths, observer retrain flag, and bot logging away from production."""
    import bot_core.logging as bot_logging
    import bot_core.tasks as bot_tasks
    import ml
    import ml.anomaly
    import ml.burnout
    import ml.corrector
    import ml.engine
    import ml.federated
    import ml.forecast
    import ml.graph_ml
    import ml.growth
    import ml.unaddressed
    import ml.work_anomaly
    import routes.observer as observer_routes

    models_dir = tmp_path / "_isolated_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    models_str = str(models_dir)

    for mod in (
        ml,
        ml.anomaly,
        ml.burnout,
        ml.corrector,
        ml.engine,
        ml.federated,
        ml.forecast,
        ml.graph_ml,
        ml.growth,
        ml.unaddressed,
        ml.work_anomaly,
    ):
        monkeypatch.setattr(mod, "MODELS_DIR", models_str)

    clients_dir = models_dir / "federated_clients"
    monkeypatch.setattr(ml.anomaly, "ANOMALY_MODEL_PATH", str(models_dir / "anomaly_iforest.joblib"))
    monkeypatch.setattr(ml.burnout, "BURNOUT_MODEL_PATH", str(models_dir / "burnout_iforest.joblib"))
    monkeypatch.setattr(ml.corrector, "CORRECTOR_MODEL_PATH", str(models_dir / "score_corrector.joblib"))
    monkeypatch.setattr(ml.corrector, "SCALER_PATH", str(models_dir / "corrector_scaler.joblib"))
    monkeypatch.setattr(ml.engine, "TRAINING_HISTORY_PATH", str(models_dir / "training_history.json"))
    monkeypatch.setattr(ml.federated, "GLOBAL_MODEL_PATH", str(models_dir / "federated_global.joblib"))
    monkeypatch.setattr(ml.federated, "HISTORY_PATH", str(models_dir / "federated_history.json"))
    monkeypatch.setattr(ml.federated, "CLIENTS_DIR", str(clients_dir))
    monkeypatch.setattr(ml.graph_ml, "GRAPH_FADE_PATH", str(models_dir / "graph_fade.joblib"))
    monkeypatch.setattr(ml.unaddressed, "RISK_MODEL_PATH", str(models_dir / "unaddressed_risk.joblib"))

    monkeypatch.setattr(observer_routes, "_MODELS_DIR", models_str)
    monkeypatch.setattr(observer_routes, "_RETRAIN_FLAG_FILE", str(models_dir / ".retrain_requested"))

    monkeypatch.setattr(bot_logging, "LOG_FILE", str(tmp_path / "skillsync_bot.log"))
    monkeypatch.setattr(bot_tasks, "_ensure_heartbeat_thread", lambda: None)


@pytest.fixture()
def app(monkeypatch):
    flask_app.config.update(
        TESTING=True,
        WTF_CSRF_ENABLED=False,
    )
    monkeypatch.setattr(
        "routes.dashboard.ml_engine.get_model_status",
        lambda: {
            "anomaly_precision": {},
            "burnout_precision": {},
            "health": {"drift_detected": False, "drift_reasons": []},
            "growth": {"trained": False, "guild_count": 0},
            "federated": {"trained": False, "history": []},
        },
    )
    with flask_app.app_context():
        db.drop_all()
        db.create_all()
    yield flask_app
    with flask_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


def login_discord(client, guilds):
    with client.session_transaction() as session:
        session["user"] = {"id": "admin-1", "name": "Admin"}
        session["accessible_guilds"] = [
            {"id": str(guild_id), "name": f"Guild {guild_id}"} for guild_id in guilds
        ]
        session["_csrf_token"] = "csrf-test"


def login_workspace(client, member):
    with client.session_transaction() as session:
        session["ws_org_id"] = member.org_id
        session["ws_member_id"] = member.id
        session["ws_member_role"] = member.role
        session["ws_member_name"] = member.name
        session["ws_org_name"] = member.organisation.name
        session["ws_org_slug"] = member.organisation.slug
        session["_csrf_token"] = "csrf-test"


@pytest.fixture()
def csrf_headers():
    return {"X-CSRF-Token": "csrf-test"}


@pytest.fixture()
def auth_headers():
    return {"X-CSRF-Token": "csrf-test"}
