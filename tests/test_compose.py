"""Static guards on the shipped container files — cheap to run, and each one pins a
property that is easy to lose in an innocent-looking edit."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]
DIGEST_PINNED = re.compile(r"^[\w.\-/]+:[\w.\-]+@sha256:[0-9a-f]{64}$")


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
