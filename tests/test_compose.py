"""Static guards on the shipped container files — cheap to run, and each one pins a
property that is easy to lose in an innocent-looking edit."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]
LANGFUSE_TEXT = (ROOT / "compose.langfuse.yaml").read_text(encoding="utf-8")
LANGFUSE = yaml.safe_load(LANGFUSE_TEXT)["services"]
COMPOSE_FILES = {"compose.yaml": SERVICES, "compose.langfuse.yaml": LANGFUSE}
DIGEST_PINNED = re.compile(r"^[\w.\-/]+:[\w.\-]+@sha256:[0-9a-f]{64}$")
# An env var whose value would be a credential if written out.
SECRETISH = re.compile(r"PASSWORD|SECRET|SALT|ENCRYPTION_KEY|(^|_)AUTH$|_KEY$|DATABASE_URL")
REQUIRED_FROM_ENV = re.compile(r"\$\{(\w+):\?[^}]*\}")
# Ollama ignores the key; a hosted gateway gets a real one from .env.
DUMMY_DEFAULTS = {"LLM_API_KEY": "${LLM_API_KEY:-ollama}"}


def test_only_the_api_is_published_and_only_on_loopback():
    published = {name: svc.get("ports") for name, svc in SERVICES.items() if svc.get("ports")}
    assert list(published) == ["api"]
    assert all(str(p).startswith("127.0.0.1:") for p in published["api"])
    assert all(svc.get("network_mode") is None for svc in SERVICES.values())


def test_no_secret_is_written_into_compose():
    """The database password is interpolated from .env and required, never a literal."""
    pw = SERVICES["pgvector"]["environment"]["POSTGRES_PASSWORD"]
    assert pw.startswith("${POSTGRES_PASSWORD:?")
    assert SERVICES["api"]["environment"]["PGPASSWORD"].startswith("${POSTGRES_PASSWORD:?")
    assert "password" not in SERVICES["api"]["environment"]["PGVECTOR_DSN"].lower()


def test_api_waits_for_a_completed_seed_and_mounts_the_catalog_read_only():
    api = SERVICES["api"]
    assert api["depends_on"]["seed"]["condition"] == "service_completed_successfully"
    assert "catalog:/data:ro" in api["volumes"]
    assert api["environment"]["VECTOR_STORE"] == "pgvector"
    assert "healthcheck" in api


def test_pulled_images_are_pinned_by_digest():
    for name, svc in SERVICES.items():
        if "build" in svc or name == "api":  # built here, FROM pinned bases (below)
            continue
        assert DIGEST_PINNED.match(svc["image"]), f"{name} image not digest-pinned"


def test_langfuse_overlay_images_are_pinned_by_digest():
    for name, svc in LANGFUSE.items():
        if name == "api":  # extends the locally built service, adds no image
            assert "image" not in svc and "build" not in svc
            continue
        assert DIGEST_PINNED.match(svc["image"]), f"{name} image not digest-pinned"


def test_a_plain_compose_up_starts_exactly_what_it_did_before_tracing():
    """Langfuse lives in an overlay that only `-f compose.langfuse.yaml` reads: no
    profile, no auto-loaded override file, and tracing stays off in the base stack."""
    assert set(SERVICES) == {"pgvector", "ollama", "seed", "api"}
    assert all("profiles" not in svc for svc in SERVICES.values())
    for auto_loaded in ("compose.override.yaml", "compose.override.yml",
                        "docker-compose.override.yaml", "docker-compose.override.yml"):
        assert not (ROOT / auto_loaded).exists(), auto_loaded
    assert not any(k.startswith(("LIBRARIAN_TRACING", "LANGFUSE_", "OTEL_"))
                   for k in SERVICES["api"]["environment"])


def test_every_published_port_is_loopback_and_the_overlay_publishes_only_langfuse():
    for fname, services in COMPOSE_FILES.items():
        for name, svc in services.items():
            assert svc.get("network_mode") is None, f"{fname}: {name}"
            for port in svc.get("ports", []):
                assert str(port).startswith("127.0.0.1:"), f"{fname}: {name} publishes {port}"
    published = [name for name, svc in LANGFUSE.items() if svc.get("ports")]
    assert published == ["langfuse-web"]


def _env_items():
    for fname, services in COMPOSE_FILES.items():
        for name, svc in services.items():
            env = svc.get("environment") or {}
            assert isinstance(env, dict), f"{fname}: {name} environment must be a mapping"
            for key, value in env.items():
                yield fname, name, key, str(value)


def test_no_secret_is_a_literal_in_any_compose_file():
    """Every credential is `${VAR:?...}` — required from .env, no default — or, for a
    connection URL, has its password slot interpolated that way."""
    checked = 0
    for fname, name, key, value in _env_items():
        if not SECRETISH.search(key) or value == DUMMY_DEFAULTS.get(key):
            continue
        checked += 1
        where = f"{fname}: {name}.{key}"
        if key == "DATABASE_URL":
            assert re.search(r"://[^:/@]+:\$\{\w+:\?[^}]*\}@", value), where
        else:
            assert REQUIRED_FROM_ENV.fullmatch(value), where
    assert checked >= 15  # the walk really saw the Langfuse credentials
    redis = LANGFUSE["langfuse-redis"]["command"]
    assert REQUIRED_FROM_ENV.fullmatch(redis[redis.index("--requirepass") + 1])
    # Belt and braces: no long hex run (a generated key) anywhere but an image digest.
    for path in (ROOT / "compose.yaml", ROOT / "compose.langfuse.yaml"):
        text = re.sub(r"sha256:[0-9a-f]{64}", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"[0-9a-fA-F]{24,}|[ps]k-lf-\w", text), path


def test_every_required_langfuse_setting_has_a_placeholder_in_env_example():
    example = {
        ln.split("=", 1)[0] for ln in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if "=" in ln and not ln.startswith("#")
    }
    required = set(REQUIRED_FROM_ENV.findall(LANGFUSE_TEXT))
    assert required and required <= example, required - example


def test_overlay_turns_tracing_on_for_the_api_and_exports_to_the_initialised_project():
    api = LANGFUSE["api"]
    env, web = api["environment"], LANGFUSE["langfuse-web"]["environment"]
    assert env["LIBRARIAN_TRACING"] == "otlp"
    assert env["LANGFUSE_HOST"] == "http://langfuse-web:3000"
    # The API exports with exactly the key pair Langfuse creates headlessly at start-up.
    assert env["LANGFUSE_PUBLIC_KEY"].split(":?")[0] == web["LANGFUSE_INIT_PROJECT_PUBLIC_KEY"].split(":?")[0]
    assert env["LANGFUSE_SECRET_KEY"].split(":?")[0] == web["LANGFUSE_INIT_PROJECT_SECRET_KEY"].split(":?")[0]
    for init in ("ORG_ID", "PROJECT_ID", "USER_EMAIL", "USER_PASSWORD"):
        assert web[f"LANGFUSE_INIT_{init}"], init
    assert api["depends_on"]["langfuse-web"]["condition"] == "service_healthy"
    assert web["TELEMETRY_ENABLED"] == "false"


def test_dockerfiles_build_from_pinned_bases_and_run_as_non_root():
    for path in (ROOT / "Dockerfile", ROOT / "docker/ollama-cpu/Dockerfile"):
        text = path.read_text(encoding="utf-8")
        syntax = re.match(r"# syntax=(\S+)\n", text)
        assert syntax and DIGEST_PINNED.match(syntax.group(1)), path
        bases = re.findall(r"^ARG (?:PYTHON_IMAGE|BASE)=(\S+)$", text, re.M)
        assert bases and all(DIGEST_PINNED.match(b) for b in bases), path
    app = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER librarian$", app, re.M)


def test_build_context_never_ships_data_tests_or_secrets():
    lines = {
        ln.strip() for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    }
    for must in (".git", "tests/", "logs/", "*.duckdb", "catalog/", ".env", ".venv/", "demo/"):
        assert must in lines, f".dockerignore lost {must}"
