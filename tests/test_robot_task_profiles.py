import json
from pathlib import Path

PROFILES = Path(__file__).parents[1] / "configs" / "robots"


def test_five_robot_profiles_have_unique_hosts_and_explicit_readiness():
    rows = [json.loads((PROFILES / f"robot{i:02}.json").read_text()) for i in range(1, 6)]
    assert [row["robot_id"] for row in rows] == [f"{i:02}" for i in range(1, 6)]
    assert len({row["ssh"]["host"] for row in rows}) == 5
    for row in rows:
        assert row["task"]["name"]
        assert row["task"]["instruction"]
        assert row["task"]["ordered_stages"]
        assert isinstance(row["runtime"]["robot_config_verified"], bool)
        if not row["runtime"]["robot_config_verified"]:
            assert row["runtime"].get("blocker")


def test_assigned_robot_task_files_match_profile_instructions():
    for rid in ("01", "02", "03", "05"):
        profile = json.loads((PROFILES / f"robot{rid}.json").read_text())
        task_file = profile["task"]["task_file"]
        assert task_file == f"configs/robots/robot{rid}.task.txt"
        instruction = (PROFILES / f"robot{rid}.task.txt").read_text().strip()
        assert profile["task"]["instruction"] == instruction
