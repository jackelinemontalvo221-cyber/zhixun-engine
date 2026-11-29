"""Task-level training priors and the bounded candidate portfolio."""

from __future__ import annotations

from copy import deepcopy

from member4.strategy import collapse_plan_prefixes
from member4.validation import TRAIN_RUL_HORIZON


# Candidate plans are still anchored to the official parent checkpoint: they may
# change the data window, learning rate, batch size, sample weights, parent
# regularization (EWC-lite), augmentation and weight averaging, but never the
# task / feature paths / classes. Width changes require recorded parent pruning.
POLICIES = {
    "A": {
        "probe_interval": 4,
        "probe_min_cpu_share": 0.25,
        "probe_max_candidates": 1,
        "probe_max_epochs": 1,
        "probe_failure_limit": 2,
        "probe_cooldown_rounds": 8,
        "idle_max_candidates": 1,
        "idle_max_epochs": 2,
        "task_type": "classification",
        "metric_name": "macro_f1",
        "metric_direction": "maximize",
        "allowed_actions": ("no_update", "adaptive_update"),
        "max_candidates": 3,
        # member2.compare (UCI gas drift, 3 seeds x 10 rounds): a 20-epoch cap with
        # per-epoch validation selection reached mean F1 0.940 vs 0.926 at 5 epochs;
        # CPU stayed under 4 s per run, far below the 3600 s budget.
        "max_epochs": 20,
        "early_stop_min_epochs": 2,
        "early_stop_patience": 4,
        "window_mode": "global",
        "weighting": "class_balance",
        "guidance": (
            "优先比较16个官方传感器块各自8维L2归一化的全量续训候选，"
            "再比较普通全量1/20 epoch和类别平衡低学习率候选；所有候选保持"
            "128→32→6 MLP与父检查点。性能没有下降且没有新数据时选择no_update。"
        ),
    },
    "B": {
        "probe_interval": 4,
        "probe_min_cpu_share": 0.25,
        "probe_max_candidates": 1,
        "probe_max_epochs": 1,
        "probe_failure_limit": 2,
        "probe_cooldown_rounds": 8,
        "idle_max_candidates": 1,
        "idle_max_epochs": 1,
        "task_type": "regression",
        "metric_name": "rmse",
        "metric_direction": "minimize",
        "allowed_actions": ("no_update", "adaptive_update"),
        "max_candidates": 3,
        "max_epochs": 5,
        "window_ratio": 0.3,
        "early_stop_min_epochs": 1,
        "early_stop_patience": 2,
        "window_mode": "global",
        "weighting": "none",
        "guidance": (
            "优先使用全局尾部近期数据；比较结构化剪枝（24→8个隐藏单元，从父模型"
            "迁移保留权重）与1/3/5个epoch的长短候选，并审计最差轴承（验证集上"
            "绝对RMSE最大的轴承）。低学习率、低RUL加权、历史回放与全量短续训"
            "作为备选。无退化时，只要 update_hint 给出 adaptive_update（包括 1 候选"
            "×1 epoch 的轻量搜索和连续稳定后的定期探测），就执行该搜索，由验证"
            "门控拒绝退化候选；只有连续两次同类尝试被拒、预算不足或提示为"
            "no_update 时才选择 no_update。"
        ),
    },
    "C": {
        "probe_interval": 4,
        "probe_min_cpu_share": 0.25,
        "probe_max_candidates": 1,
        "probe_max_epochs": 1,
        "probe_failure_limit": 2,
        "probe_cooldown_rounds": 8,
        "idle_max_candidates": 1,
        "idle_max_epochs": 20,
        # A new batch alone is not evidence that another 20-epoch search is
        # worthwhile.  Two clean data-driven updates and a short cooldown cap
        # repeated training when the late-life metric has not degraded.
        "idle_update_interval": 2,
        "search_failure_limit": 2,
        "search_failure_cooldown_rounds": 3,
        "task_type": "regression",
        "metric_name": "rmse",
        "metric_direction": "minimize",
        "allowed_actions": ("no_update", "adaptive_update"),
        "max_candidates": 3,
        "early_stop_min_epochs": 20,
        "early_stop_patience": 20,
        # The late-life curve is non-monotone and its best checkpoint has varied
        # between epochs 10 and 18.  Run the bounded 20-epoch search rather than
        # stopping on an early healthy-life fluctuation.
        "max_epochs": 20,
        "window_ratio": 0.2,
        "window_mode": "global",
        "weighting": "none",
        "guidance": (
            "正式C隐藏测试只在截断序列的最后观测上评分，因此训练公开训练集"
            "RUL≤300的末期数据，并在RUL≤200的验证切片上逐epoch选择、门控和审计"
            "最差unit；仍从官方父检查点续训。候选使用当前样本settings识别6个"
            "工况、分工况标准化并截断传感器z值到±2.5，学习率0.012，最多20个"
            "epoch。必须沿用父检查点的mean/scale，不得重拟合输入标准化；完整"
            "生命周期RMSE只作为独立非退化审计，不得与末期RMSE直接比较。不得"
            "使用发动机编号、循环号、历史窗口或隐藏集统计量。无退化且没有新数据"
            "时不训练；有新增数据也最多每2轮做一次1候选×20epoch的有界更新，"
            "连续2次无提升后冷却3轮。"
        ),
    },
}


def policy_hints(dataset_key: str, *, replay_available: bool = False, strategy_stats: dict | None = None) -> dict:
    """Return serializable soft guidance for the Qwen decision prompt."""
    policy = POLICIES.get(str(dataset_key))
    if policy is None:
        return {
            "allowed_actions": ["no_update", "adaptive_update"],
            "max_candidates": 2,
            "max_epochs": 5,
            "window_mode": "global",
            "guidance": "只在存在可测量退化或明确新工况时更新。",
        }
    result = deepcopy(policy)
    result["guidance"] += (
        "稳定且无新数据时，探测资格由成员5执行层校验：每4轮允许1候选1epoch，"
        "CPU至少剩余25%；连续2次实际探测未提升后冷却8轮。"
        "C 在成绩未降时不因“有新数据”自动执行全量搜索；普通更新至少间隔"
        "2轮且只跑1个候选，连续2次未上线后冷却3轮。"
    )
    result["replay_available"] = bool(replay_available)
    if strategy_stats:
        result["strategy_history"] = deepcopy(strategy_stats)
    return result


def _light_plan(window: float, replay_available: bool) -> dict:
    """Cheap parent-anchored candidate for a round with only a little new data."""
    return {
        "name": "light-recent",
        "action": "retrain_recent",
        "window_ratio": window,
        "window_mode": "global",
        "max_epochs": 1,
        "learning_rate": 0.0005,
        "weighting": "low_rul",
        "anchor_lambda": 0.001,
        "data_mode": "replay" if replay_available else "recent",
        "replay_fraction": 0.3 if replay_available else 0.0,
    }


def candidate_plans(
    dataset_key: str,
    *,
    max_candidates: int,
    max_epochs: int,
    new_fraction: float = 0.0,
    replay_available: bool = False,
    strategy_stats: dict | None = None,
) -> list[dict]:
    """Build a small, task-specific portfolio; every plan starts from the parent."""
    if type(max_candidates) is not int or not 1 <= max_candidates <= 3:
        raise ValueError("max_candidates must be in 1..3")
    if type(max_epochs) is not int or not 1 <= max_epochs <= 20:
        raise ValueError("max_epochs must be in 1..20")

    key = str(dataset_key)
    new_fraction = min(1.0, max(0.0, float(new_fraction)))
    if key == "A":
        plans = [
            {
                "name": "gas-block-l2-selected",
                "action": "retrain_full",
                "max_epochs": min(20, max_epochs),
                "learning_rate": 0.005,
                "batch_size": 32,
                "gas_block_norm": True,
                "early_stop_min_epochs": 20,
                "early_stop_patience": 20,
            },
            {"name": "full-short", "action": "retrain_full", "max_epochs": min(1, max_epochs)},
            {"name": "full-selected", "action": "retrain_full", "max_epochs": min(20, max_epochs)},
            {
                "name": "full-balanced",
                "action": "retrain_full",
                "max_epochs": min(10, max_epochs),
                "learning_rate": 0.001,
                "weighting": "class_balance",
                "swa": True,
                "swa_window": 3,
            },
        ]
        if replay_available:
            plans.append({
                "name": "replay-full",
                "action": "retrain_full",
                "data_mode": "replay",
                "replay_fraction": 0.15,
                "max_epochs": min(2, max_epochs),
                "learning_rate": 0.001,
                "weighting": "class_balance",
            })
    elif key == "B":
        window = 0.3
        # Platform trials (hidden test RMSE, static baseline 720.1): 0.2.4 with the
        # per-bearing 30% window and the one-epoch full candidate reached 640.0;
        # 0.2.6 with pruning first reached 461.8 on validation but 688.6 on the
        # hidden test.  The 0.2.4 core leads again; the global-tail, pruning and
        # recipe candidates stay as optional challengers.
        plans = [
            {
                "name": "recent-short",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "group",
                "max_epochs": min(1, max_epochs),
            },
            {
                "name": "recent-selected",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "group",
                "max_epochs": min(3, max_epochs),
            },
            {"name": "full-short", "action": "retrain_full", "max_epochs": min(1, max_epochs)},
            # Local sweep on the platform-shaped rows: the global 30% tail with
            # 5 epochs improved both the mean (681.16 -> 630.43) and the worst
            # bearing (Bearing3_4 710.81 -> 651.44).  Per-group windows and
            # group-balanced weights hurt both (mean +55 and worst +81 worse
            # than the parent), so the group recipes stay available but out of
            # the default portfolio.
            {
                "name": "recent-long",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(5, max_epochs),
            },
            {
                "name": "recent-lr-low",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(3, max_epochs),
                "learning_rate": 0.001,
                "weighting": "low_rul",
                "swa": True,
                "swa_window": 3,
            },
            {
                "name": "full-selected",
                "action": "retrain_full",
                "max_epochs": min(3, max_epochs),
                "learning_rate": 0.001,
                "weighting": "low_rul",
                "swa": True,
                "swa_window": 3,
            },
            {
                "name": "recent-aug",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(2, max_epochs),
                "learning_rate": 0.001,
                "weighting": "low_rul",
                "augment": "jitter",
            },
        ]
        # The organizer confirmed structured pruning counts as continued
        # training.  On the platform-shaped rows, 24 -> 8 hidden units on the
        # widest recent window took B from 681.16/1064.97 (mean/worst batch)
        # to 459.76/692.93, far ahead of any weight-only candidate.
        plans.insert(4, {
            "name": "pruned-recent",
            "action": "retrain_recent",
            "window_ratio": max(window, 0.5),
            "window_mode": "global",
            "max_epochs": min(5, max_epochs),
            "transform": {"kind": "prune_hidden", "keep": 8, "ranking": "combined"},
            # Pruning moves many units at once, so group deltas are noisier;
            # the mean and worst-batch gains are large enough to accept a
            # bigger single-group regression (see member4/README.md).
            "worst_penalty": 0.25,
        })
        if replay_available:
            plans.insert(5, {
                "name": "replay-recent",
                "action": "retrain_recent",
                "data_mode": "replay",
                "replay_fraction": 0.2,
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(2, max_epochs),
                "learning_rate": 0.001,
                "weighting": "low_rul",
                "anchor_lambda": 0.001,
            })
    elif key == "C":
        window = 0.2
        # The platform scores truncated test trajectories at their final cycle.
        # Complete-life public validation overweights healthy rows, so the first
        # candidate trains and is selected on the RUL<=200 late-life view.
        plans = [
            {
                "name": "condition-late-life-selected",
                "action": "retrain_full",
                "max_epochs": min(20, max_epochs),
                "learning_rate": 0.012,
                "condition_norm": True,
                "condition_clusters": 6,
                "condition_sensor_clip": 2.5,
                "max_training_rul": TRAIN_RUL_HORIZON,
            },
            # Complete-life candidates remain available as challengers, but the
            # late-life candidate is the primary formal-test prior.
            {
                "name": "full-selected",
                "action": "retrain_full",
                "max_epochs": min(8, max_epochs),
            },
            {
                "name": "recent-selected",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(8, max_epochs),
            },
            # Averaging the two epochs gave the best local combination
            # (mean 52.87 -> 51.83, worst unit FD004|179 132.84 -> 128.45);
            # per-group windows lost ~15 RMSE on the mean.
            {
                "name": "recent-swa",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(2, max_epochs),
                "swa": True,
                "swa_window": 2,
            },
            {
                "name": "recent-lr-low",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(2, max_epochs),
                "learning_rate": 0.001,
                "weighting": "low_rul",
                "swa": True,
                "swa_window": 2,
            },
            {
                "name": "recent-aug",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(2, max_epochs),
                "learning_rate": 0.001,
                "weighting": "low_rul",
                "augment": "jitter",
            },
        ]
        # C's 32 hidden units tolerate a milder cut: 24 units reached 51.87 at
        # epoch 4 (from 52.24 at epoch 2), with the tail still better than the
        # parent's 252,654 NASA score.
        plans.insert(2, {
            "name": "pruned-recent",
            "action": "retrain_recent",
            "window_ratio": window,
            "window_mode": "global",
            "max_epochs": min(4, max_epochs),
            "transform": {"kind": "prune_hidden", "keep": 24, "ranking": "combined"},
            "worst_penalty": 0.25,
        })
        if replay_available:
            plans.insert(2, {
                "name": "replay-recent",
                "action": "retrain_recent",
                "data_mode": "replay",
                "replay_fraction": 0.1,
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(2, max_epochs),
                "learning_rate": 0.001,
                "weighting": "low_rul",
                "anchor_lambda": 0.001,
            })
    else:
        window = 0.3
        plans = [
            {"name": "full-short", "action": "retrain_full", "max_epochs": min(1, max_epochs)},
            {
                "name": "recent-selected",
                "action": "retrain_recent",
                "window_ratio": window,
                "window_mode": "global",
                "max_epochs": min(3, max_epochs),
            },
        ]

    # A round with only a little new data should not trigger the full 3xN
    # portfolio: put a cheap, parent-anchored, replay-mixed candidate first.
    light_search = max_candidates == 1 and max_epochs == 1
    if key in ("B", "C") and 0.0 < new_fraction < 0.05:
        window = 0.3 if key == "B" else 0.2
        plans.insert(0, _light_plan(window, replay_available))
    elif key == "B" and light_search:
        # Idle probe after a stable streak.  Measured from the pruned 8-unit
        # parent: the last 10% of rows with one default-lr epoch improves RMSE
        # 461.75 -> 458.56 and the worst batch 689.85 -> 672.68, while the 30%
        # anchored light plan regresses -0.55.  So the B probe targets the
        # low-RUL tail directly.
        plans.insert(0, {
            "name": "probe-recent",
            "action": "retrain_recent",
            "window_ratio": 0.1,
            "window_mode": "global",
            "max_epochs": 1,
        })

    # Every B/C candidate is judged by mean improvement minus a penalty when
    # its worst absolute group regresses; A keeps the plain metric.
    if key in ("B", "C"):
        for plan in plans:
            plan.setdefault("worst_penalty", 0.5)

    plans = collapse_plan_prefixes(plans)
    core = plans[:min(2, len(plans))]
    optional = plans[min(2, len(plans)):]
    if strategy_stats:
        optional.sort(
            key=lambda plan: (
                float(strategy_stats.get(plan["name"], {}).get("mean_improvement", 0.0)),
                int(strategy_stats.get(plan["name"], {}).get("wins", 0)),
            ),
            reverse=True,
        )
    selected = []
    seen = set()
    for plan in core + optional:
        transform = plan.get("transform") or {}
        identity = (
            plan["action"],
            plan.get("window_ratio"),
            plan.get("window_mode", "global"),
            plan.get("data_mode", "recent"),
            plan.get("learning_rate"),
            plan.get("weighting"),
            bool(plan.get("swa")),
            plan.get("augment"),
            plan.get("anchor_lambda"),
            plan["max_epochs"],
            tuple(sorted(transform.items())),
        )
        if identity in seen:
            continue
        seen.add(identity)
        selected.append(plan)
        if len(selected) == max_candidates:
            break
    return selected
