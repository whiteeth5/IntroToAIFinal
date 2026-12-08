"""config.toml: values reach the code, overrides merge, typos are caught."""
import subprocess
import sys
from pathlib import Path

import pytest

from bayes.network import CPTs
from mdp.warehouse import WarehouseParams
from shared import config
from shared.schemas import DIFFICULTY_SEEDS
from sim.world import WorldConfig

ROOT = Path(__file__).resolve().parent.parent


def test_dataclass_defaults_come_from_config():
    assert WarehouseParams().gamma == config.get("mdp.gamma")
    assert CPTs().p_weight_dev == config.get("bayes.cpts.p_weight_dev")
    assert WorldConfig().deadline_slack == config.get("sim.world.deadline_slack")
    assert DIFFICULTY_SEEDS == config.get("seeds")


def test_every_config_key_is_used_by_its_dataclass():
    # config_defaults raises on unknown keys at import time; this checks the reverse
    assert set(config.get("mdp")) - {"solver", "sensitivity"} <= set(WarehouseParams.__dataclass_fields__)


def _run(code, override):
    env = {"WAREHOUSE_CONFIG": str(override), "PATH": ""}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                          capture_output=True, text=True)


def test_override_file_changes_only_its_keys(tmp_path):
    f = tmp_path / "exp.toml"
    f.write_text("[mdp]\ngamma = 0.8\n[rl]\nepisodes = 7\n")
    r = _run("from mdp.warehouse import WarehouseParams as P; from shared.config import get;"
             "print(P().gamma, P().p_arrival, get('rl.episodes'))", f)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["0.8", str(WarehouseParams().p_arrival), "7"]


def test_override_typo_is_an_error(tmp_path):
    f = tmp_path / "typo.toml"
    f.write_text("[mdp]\ngama = 0.8\n")
    r = _run("import shared.schemas", f)
    assert r.returncode != 0 and "unknown config key 'mdp.gama'" in r.stderr
