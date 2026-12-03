"""Task-difficulty-based trial count allocation for free-creation mode.

Maps task difficulty to formal test-case (trial) count bounds:
  - simple: 1 trial    (1..1)
  - medium: 2-3 trials (2..3)
  - hard:   3-5 trials (3..5)

Default selection mode is ``auto``, which classifies task difficulty from the
natural-language prompt deterministically at project creation; callers may also
select ``simple``, ``medium``, or ``hard`` manually via CLI, API, or Web GUI.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class DifficultyProfile:
    name: str
    min_trials: int
    max_trials: int
    label_zh: str
    label_en: str

    @property
    def trial_count_label(self) -> str:
        return str(self.min_trials) if self.min_trials == self.max_trials else f"{self.min_trials}-{self.max_trials}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "min_trials": self.min_trials,
            "max_trials": self.max_trials,
            "trial_count_label": self.trial_count_label,
            "label_zh": self.label_zh,
            "label_en": self.label_en,
        }


DIFFICULTY_PROFILES: dict[str, DifficultyProfile] = {
    "simple": DifficultyProfile("simple", 1, 1, "简单", "Simple"),
    "medium": DifficultyProfile("medium", 2, 3, "中等", "Medium"),
    "hard": DifficultyProfile("hard", 3, 5, "困难", "Hard"),
}
DIFFICULTY_LEVELS: tuple[str, ...] = ("simple", "medium", "hard")
DIFFICULTY_SELECTIONS: tuple[str, ...] = ("auto", *DIFFICULTY_LEVELS)
DEFAULT_DIFFICULTY_SELECTION = "auto"

# Bidirectional / opposite-action pairs indicating distinct operating phases.
# Avoid treating adjective "lower <part>" (e.g. "lower pulley") as a lowering verb.
_OPPOSITE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("fold_unfold",
     r"\b(?:fold(?:s|ed|ing)?|close(?:s|d|ing)?|collapse(?:s|d|ing)?)\b|折叠|收拢|合拢",
     r"\b(?:unfold(?:s|ed|ing)?|deploy(?:s|ed|ing)?|open(?:s|ed|ing)?)\b|展开|打开|撑开"),
    ("lift_lower",
     r"\b(?:lift(?:s|ed|ing)?|raise(?:s|ed|ing)?|elevate(?:s|d|ing)?|hoist(?:s|ed|ing)?)\b|抬升|升起|举升|提升",
     r"\b(?:lower(?:s|ed|ing)?(?:\s+(?:the|it|a|an|back|down|load|platform|follower|weight|arm\b))|descend(?:s|ed|ing)?|revers(?:e|es|ed|ing))\b|下降|降下|反转|回落"),
    ("lock_unlock",
     r"\b(?:lock(?:s|ed|ing)?|latch(?:es|ed|ing)?|clamp(?:s|ed|ing)?|engage(?:s|d|ing)?|grasp(?:s|ed|ing)?|grip(?:s|ped|ping)?)\b|锁紧|锁止|锁定|卡紧|夹紧|啮合|接合|抓取",
     r"\b(?:unlock(?:s|ed|ing)?|unlatch(?:es|ed|ing)?|release(?:s|d|ing)?|disengage(?:s|d|ing)?|unclamp(?:s|ed|ing)?)\b|解锁|松开|释放|脱离|分离"),
    ("extend_retract",
     r"\b(?:extend(?:s|ed|ing)?|push(?:es|ed|ing)?|advance(?:s|d|ing)?|forward)\b|伸出|推出|前进|正转|推程",
     r"\b(?:retract(?:s|ed|ing)?|pull(?:s|ed|ing)?|withdraw(?:s|n|ing)?|reverse|backward)\b|缩回|拉回|后退|反转|回程"),
)

# High-complexity multi-subsystem / precision / coupled mechanisms.
_HARD_MECHANISMS = re.compile(
    r"\b(?:torsen|differential|escapement|clockwork|clock\s+mechanism|mechanical\s+watch|"
    r"gearbox|transmission|multi[- ]speed|steam\s+engine|internal\s+combustion|piston\s+and\s+valve|"
    r"clutch|vernier|caliper|umbrella|multi[- ]finger|three[- ]finger|robotic\s+(?:hand|leg|arm|gripper)|"
    r"butterfly\s+knife|balisong|folding\s+knife|switchblade|coin\s+sorter|geneva\s+(?:drive|wheel)|"
    r"planetary\s+gear(?:box|set|train)?|harmonic\s+drive|cycloidal|indexing\s+table|compound\s+gear)\b|"
    r"托森|差速器|擒纵|钟表|变速箱|传动箱|多档变速|蒸汽机|离合器|游标卡尺|精密卡尺|活动量爪|卡尺|"
    r"雨伞|多骨伞|多指|三指|机械手|手爪|机械腿|机器人后腿|后腿机构|蝴蝶刀|折叠刀|折刀|多态折叠|"
    r"硬币分拣|分拣机构|槽轮|行星齿轮箱|谐波减速|摆线|分度机构",
    re.I,
)

# Medium-complexity multi-link / threaded / folding / clamping mechanisms.
_MEDIUM_MECHANISMS = re.compile(
    r"\b(?:scissor\s+lift|scissor\s+mechanism|four[- ]bar|linkage|toggle\s+clamp|vise|vice|"
    r"screw\s+jack|lead\s+screw|folding\s+stool|folding\s+chair|rack\s+and\s+pinion|"
    r"gear\s+reducer|gear\s+train|syringe|ratchet\s+wrench|pawl|cam\s+box|gripper|clamp|"
    r"parallel\s+jaw|sliding\s+bolt|deadbolt|door\s+latch|tripod)\b|"
    r"剪叉|四连杆|连杆机构|肘节|夹具|台钳|千斤顶|丝杠|螺杆升降|折叠凳|折叠椅|齿轮齿条|"
    r"齿轮减速|减速器|注射器|棘轮扳手|棘爪|平行夹爪|门闩|插销|三脚架",
    re.I,
)

# Self-locking, holding, stopping, ratcheting, braking, indexing behaviors.
_HOLD_LOCK_FEATURES = re.compile(
    r"\b(?:not\s+back[- ]?drive|non[- ]?back[- ]?driving|self[- ]?lock(?:ing)?|hold(?:s|ing)?\s+(?:its\s+)?(?:height|position|load|shape|payload)|"
    r"ratchet|pawl|detent|escapement|indexing|brake|braking|over[- ]?center|locking\s+screw|"
    r"stop\s+must\s+keep|mechanical\s+stop|end[- ]?stop|without\s+tipping|without\s+slipping)\b|"
    r"自锁|防回退|不回退|保持(?:高度|位置|载荷|姿态|转动惯性)|棘轮|棘爪|卡扣|限位|止挡|制动|刹车|锁紧螺钉|分度|不倾倒|不打滑",
    re.I,
)

# Sequential, multi-stage, multi-mode, or coupled-operation cues.
_MULTI_STAGE_CUES = re.compile(
    r"\b(?:multi[- ]?(?:mode|stage|state|phase|step|axis|dof)|sequential(?:ly)?|dependent\s+operation|"
    r"switch(?:es|ing)?\s+between|first\b.{0,120}\bthen\b|after\s+releasing|under\s+load\s+and\s+(?:unloaded|release)|"
    r"engage\s+and\s+disengage|lock\s+and\s+unlock|mode\s+[a-z123]|stage\s+[123]|reciprocating|valve\s+timing|asymmetric)\b|"
    r"多态|多阶段|多模式|多工况|多周期|多自由度|多轴|依次|先.{1,40}再.{1,40}(?:然后|最后|并)|"
    r"切换|档位切换|顺序动作|耦合|往复|配气|换向|同步转动|空转",
    re.I | re.S,
)

# Quantitative physical targets (dimensions, loads, angles, durations, ratios).
_QUANTITY_PATTERN = re.compile(
    r"(?<!\w)\d+(?:\.\d+)?\s*(?:mm|cm|m|ml|deg|degree|degrees|°|rad|n|kn|kg|g|nm|n·m|s|sec|seconds|hz|rpm)\b|"
    r"(?<!\w)\d+\s*:\s*\d+(?!\w)|"
    r"\d+(?:\.\d+)?\s*(?:毫米|厘米|米|毫升|度|牛|千牛|千克|公斤|克|秒|转|圈)",
    re.I,
)

# Explicit load / force / torque / payload requirements.
_LOAD_PATTERN = re.compile(
    r"(?<!\w)\d+(?:\.\d+)?\s*(?:n|kn|kg|g|nm|n·m)\b|"
    r"\b(?:seated\s+load|payload|load\s+platform|carrying\s+load|torque|mechanical\s+advantage|wind\s+load|external\s+load)\b|"
    r"承重|负载|载荷|力矩|扭矩|省力比|机械增益|额定载重|推力|拉力|压力|外力",
    re.I,
)

# Requirement clauses (distinct verifiable sentences / obligations).
_CLAUSE_MARKER = re.compile(
    r"\b(?:must|shall|require(?:s|d)?|at\s+least|at\s+most|less\s+than|more\s+than|under\s+\d+|without\s+\w+ing)\b|"
    r"必须|需要|要求|至少|不少于|不超过|小于|大于|不得|不能|且不",
    re.I,
)

# Explicit trial / test-case enumeration in prompt text.
_EXPLICIT_COUNT_PATTERN = re.compile(
    r"\b([1-5])\s*(?:distinct\s+|separate\s+|formal\s+|functional\s+)?(?:trials?|test\s+cases?|tests?|load\s+cases?|scenarios?)\b|"
    r"([1-5])\s*个(?:测试)?(?:工况|场景|用例|试验)",
    re.I,
)
_ORDINAL_TRIALS = (
    (3, re.compile(r"(?:\bthird\s+(?:trial|test|case|scenario|stage|mode)\b|工况\s*[3三]|第\s*[3三]\s*(?:个)?(?:工况|测试|阶段|模式))", re.I)),
    (2, re.compile(r"(?:\bsecond\s+(?:trial|test|case|scenario|stage|mode)\b|\bin\s+the\s+first\s+trial\b.{0,120}\bin\s+the\s+second\b|工况\s*[2二]|第\s*[2二]\s*(?:个)?(?:工况|测试|阶段|模式))", re.I | re.S)),
)


def get_difficulty_profile(name: str) -> DifficultyProfile:
    if name not in DIFFICULTY_PROFILES:
        raise ValueError(f"Unknown task difficulty {name!r}; expected one of {DIFFICULTY_LEVELS}")
    return DIFFICULTY_PROFILES[name]


def _explicit_trial_floor(text: str) -> int:
    floor = 0
    for match in _EXPLICIT_COUNT_PATTERN.finditer(text):
        raw = match.group(1) or match.group(2)
        if raw:
            floor = max(floor, int(raw))
    for count, pattern in _ORDINAL_TRIALS:
        if pattern.search(text):
            floor = max(floor, count)
    return floor


def _numbered_requirement_items(text: str) -> int:
    return len(re.findall(r"(?m)^\s*(?:\d+[.)、]|[-*•]\s+|T\d+\b)", text))


def classify_task_difficulty(task_text: str) -> dict[str, Any]:
    """Deterministically classify a task description into simple (1), medium (2-3), or hard (3-5)."""
    text = (task_text or "").strip()
    score = 0
    signals: list[str] = []

    hard_hits = sorted({m.group(0).strip().lower() for m in _HARD_MECHANISMS.finditer(text)})
    if hard_hits:
        pts = 5 if len(hard_hits) == 1 else 6
        score += pts
        signals.append(f"hard_mechanism:{','.join(hard_hits[:3])}(+{pts})")

    med_hits = sorted({m.group(0).strip().lower() for m in _MEDIUM_MECHANISMS.finditer(text)})
    if med_hits:
        pts = 2 if not hard_hits else 1
        score += pts
        signals.append(f"medium_mechanism:{','.join(med_hits[:3])}(+{pts})")

    opposite_hits = []
    for label, pat_a, pat_b in _OPPOSITE_PAIRS:
        if re.search(pat_a, text, re.I) and re.search(pat_b, text, re.I):
            opposite_hits.append(label)
    if opposite_hits:
        pts = min(3, 1 + len(opposite_hits))
        score += pts
        signals.append(f"bidirectional_phases:{','.join(opposite_hits)}(+{pts})")

    hold_hits = sorted({m.group(0).strip().lower() for m in _HOLD_LOCK_FEATURES.finditer(text)})
    if hold_hits:
        pts = min(2, len(hold_hits))
        score += pts
        signals.append(f"hold_lock_stop:{len(hold_hits)}(+{pts})")

    stage_hits = list(_MULTI_STAGE_CUES.finditer(text))
    if stage_hits:
        pts = min(3, 1 + len(stage_hits))
        score += pts
        signals.append(f"multi_stage:{len(stage_hits)}(+{pts})")

    load_hits = list(_LOAD_PATTERN.finditer(text))
    if load_hits and (opposite_hits or hold_hits or hard_hits or med_hits):
        score += 1
        signals.append("coupled_load(+1)")

    quantities = len(_QUANTITY_PATTERN.findall(text))
    if quantities >= 6:
        score += 2
        signals.append(f"quantified_targets:{quantities}(+2)")
    elif quantities >= 3:
        score += 1
        signals.append(f"quantified_targets:{quantities}(+1)")

    clauses = len(_CLAUSE_MARKER.findall(text))
    bullets = _numbered_requirement_items(text)
    if clauses >= 7 or bullets >= 5:
        score += 2
        signals.append(f"requirement_density:clauses={clauses},items={bullets}(+2)")
    elif clauses >= 4 or bullets >= 3:
        score += 1
        signals.append(f"requirement_density:clauses={clauses},items={bullets}(+1)")

    explicit_floor = _explicit_trial_floor(text)
    if explicit_floor >= 2:
        signals.append(f"explicit_trials_mentioned:{explicit_floor}")

    if score >= 9 or (hard_hits and score >= 7) or explicit_floor >= 4:
        level = "hard"
    elif score >= 4 or hard_hits or explicit_floor >= 2:
        level = "medium"
    else:
        level = "simple"

    profile = DIFFICULTY_PROFILES[level]
    reason = (
        f"Auto-classified as {profile.name} ({profile.trial_count_label} trial(s), score={score})"
        + (f" based on: {'; '.join(signals)}." if signals else " based on compact single-function scope.")
    )
    return {
        "selection_mode": "auto",
        "requested_difficulty": "auto",
        "difficulty": profile.name,
        "min_trials": profile.min_trials,
        "max_trials": profile.max_trials,
        "trial_count_label": profile.trial_count_label,
        "score": score,
        "signals": signals,
        "reason": reason,
    }


def resolve_trial_policy(
    task_text: str | None = None,
    selection: str | None = DEFAULT_DIFFICULTY_SELECTION,
    *,
    max_tests_override: int | None = None,
) -> dict[str, Any]:
    """Resolve final trial count policy from auto classification or manual difficulty choice."""
    chosen = DEFAULT_DIFFICULTY_SELECTION if selection in (None, "") else str(selection).strip().lower()
    if chosen not in DIFFICULTY_SELECTIONS:
        raise ValueError(f"Unsupported task difficulty {selection!r}; expected one of {DIFFICULTY_SELECTIONS}")
    if chosen == "auto":
        policy = classify_task_difficulty(task_text or "")
    else:
        profile = get_difficulty_profile(chosen)
        policy = {
            "selection_mode": "manual",
            "requested_difficulty": chosen,
            "difficulty": profile.name,
            "min_trials": profile.min_trials,
            "max_trials": profile.max_trials,
            "trial_count_label": profile.trial_count_label,
            "score": None,
            "signals": [],
            "reason": f"Manually selected difficulty {profile.name} ({profile.trial_count_label} trial(s)).",
        }
    if max_tests_override is not None:
        if isinstance(max_tests_override, bool) or not isinstance(max_tests_override, int) or max_tests_override < 1:
            raise ValueError("max_tests_override must be a positive integer")
        policy["max_trials"] = max_tests_override
        policy["min_trials"] = min(policy["min_trials"], max_tests_override)
        policy["trial_count_label"] = (
            str(policy["min_trials"]) if policy["min_trials"] == policy["max_trials"]
            else f"{policy['min_trials']}-{policy['max_trials']}"
        )
        policy["max_tests_override"] = max_tests_override
    return policy


def trial_limits_from_mode(config: dict[str, Any] | None, *, fallback_max: int = 5) -> dict[str, Any]:
    """Read trial count limits from mode.json, preserving legacy mode.json compatibility."""
    if isinstance(config, dict) and isinstance(config.get("min_trials"), int) and isinstance(config.get("max_trials"), int):
        minimum = config["min_trials"]
        maximum = config["max_trials"]
        if minimum < 1 or maximum < minimum:
            raise ValueError(f"Invalid stored trial count range: min_trials={minimum}, max_trials={maximum}")
        label = str(minimum) if minimum == maximum else f"{minimum}-{maximum}"
        return {
            "difficulty": config.get("task_difficulty") or "custom",
            "selection_mode": config.get("task_difficulty_mode") or "manual",
            "min_trials": minimum,
            "max_trials": maximum,
            "trial_count_label": config.get("trial_count_label") or label,
            "legacy": False,
        }
    return {
        "difficulty": None,
        "selection_mode": None,
        "min_trials": 1,
        "max_trials": max(1, int(fallback_max)),
        "trial_count_label": f"1-{max(1, int(fallback_max))}",
        "legacy": True,
    }


def author_trial_guidance(limits: dict[str, Any]) -> str:
    if not limits or limits.get("legacy"):
        return ""
    minimum, maximum = limits["min_trials"], limits["max_trials"]
    diff = limits["difficulty"]
    sel = limits["selection_mode"]
    if minimum == maximum:
        return (
            f"TASK DIFFICULTY & TRIAL COUNT ({diff}, {sel}): propose EXACTLY {minimum} formal trial in "
            f"task_template.py covering the core mechanical function (required count: {minimum}). "
            "Do not split a single simple task into redundant trials, and do not omit the trial. "
        )
    return (
        f"TASK DIFFICULTY & TRIAL COUNT ({diff}, {sel}): propose between {minimum} and {maximum} distinct "
        f"formal trials in task_template.py (required range: {minimum}-{maximum}; harder tasks require more "
        "trials covering distinct operating phases, loads, locking/holding, or reversal behaviors). "
        f"Templates with fewer than {minimum} or more than {maximum} trials are rejected by the Harness. "
    )


def reviewer_trial_guidance(limits: dict[str, Any]) -> str:
    if not limits or limits.get("legacy"):
        return ""
    minimum, maximum = limits["min_trials"], limits["max_trials"]
    diff = limits["difficulty"]
    if minimum == maximum:
        return (
            f"Expected formal trial count for task difficulty '{diff}': exactly {minimum} trial. "
            "Verify that the single trial meaningfully tests the core requested function. "
        )
    return (
        f"Expected formal trial count for task difficulty '{diff}': {minimum}-{maximum} distinct trials. "
        "Report template defects if trials pad redundant duplicates or omit distinct required operating modes. "
    )
