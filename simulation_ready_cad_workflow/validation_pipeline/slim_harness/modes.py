"""Free creation mode; reuse the existing author/feedback loop."""
from __future__ import annotations
import json
from pathlib import Path
from ..mechanism.io import write_json_atomic
from .trial_difficulty import (
    DEFAULT_DIFFICULTY_SELECTION,
    author_trial_guidance,
    resolve_trial_policy,
    trial_limits_from_mode,
)

MODES = ("free",)


def available_modes(workspace=None):
    return MODES


def resolve_task(task=None):
    """Require the user's natural-language task before creating a project or calling a model."""
    if task is None or not task.strip():
        raise ValueError("Provide --task or --brief for free creation")
    return task


def configure(mode="free", *, task_text=None, task_difficulty=None, max_tests_override=None):
    if mode not in MODES:
        raise ValueError("Free creation is the only construction mode")
    config = {"mode": mode}
    if task_text is not None or task_difficulty is not None or max_tests_override is not None:
        policy = resolve_trial_policy(
            task_text,
            DEFAULT_DIFFICULTY_SELECTION if task_difficulty is None else task_difficulty,
            max_tests_override=max_tests_override,
        )
        config.update(
            task_difficulty_mode=policy["selection_mode"],
            task_difficulty=policy["difficulty"],
            min_trials=policy["min_trials"],
            max_trials=policy["max_trials"],
            trial_count_label=policy["trial_count_label"],
            difficulty_assessment=policy,
        )
    return config


def install(project, configuration):
    value = dict(configuration)
    write_json_atomic(Path(project) / "mode.json", value)
    return value


def settings(project):
    path = Path(project) / "mode.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("mode") not in MODES:
        raise ValueError("Unknown stored project mode")
    return value


def trial_limits(project, *, fallback_max=5):
    return trial_limits_from_mode(settings(project), fallback_max=fallback_max)


def author_instructions(project):
    config = settings(project)
    if not config:
        return ""
    language = ("Use English for all newly authored code comments, documentation, parameter explanations, "
                "public progress messages and reports. " if config.get("language") == "en" else "")
    trial_guidance = author_trial_guidance(trial_limits_from_mode(config))
    return ("\nEXPLICIT MODE: " + config["mode"] + ". " + language + trial_guidance +
            "Decompose the new prompt into task points and create task_template.py using the public "
            "benchmark_templates.runtime Template/Trial/Action/Check API. Declare PARAMETERS and build(p). "
            "The independent Harness reviewer reviews this template and fills the actual instance. "
            "Deliver model source, STEP, scene.json and source-bound parts.json. Source scene tests may be empty: "
            "the template owns the functional tests. Do not write binding.py or fill your own template instance. "
            "The Harness review agent maps actual parts, operations, measurements and parameters. "
            "You decide tradeoffs between mechanical design, allowed flexible models and task difficulty. "
            "To adjust difficulty, write template_adjustment.json with parameters (name/value object) and reason. "
            "The reviewer implements your parameter decisions; its advice is not a veto. Preserve the original "
            "prompt and core functions; report the actual adjusted target. Do not replace public physics or tests. "
            "All new template sources and dependencies stay in this design directory.\n")
