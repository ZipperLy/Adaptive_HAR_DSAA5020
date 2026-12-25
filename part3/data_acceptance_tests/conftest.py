from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))


def pytest_addoption(parser):
    parser.addoption("--team-root",default=str(ROOT.parent/"Adaptive_HAR_DSAA5020"))
    parser.addoption("--team-inventory",default=str(ROOT/"provenance/team_data_acceptance/team_v1_inventory.json"))


@pytest.fixture(scope="session")
def delivery(request):
    from adaptivehar_part3.team_data import TeamV1Adapter
    repo=Path(request.config.getoption("--team-root"))
    return repo,TeamV1Adapter(repo/"data/processed/v1_official",request.config.getoption("--team-inventory"))
