"""Build compact Qwen review messages from measured round evidence."""

import json


SYSTEM_MESSAGE = (
    'Return exactly {"selection":"candidate"} or {"selection":"parent"}. '
    'current_metric_improved is computed from comparable validation at the 1e-9 cutoff. '
    'If it is not true or risk_passes is not true, choose parent. '
    'If both are true, choose candidate unless comparable evidence shows a regression. '
    'History from a different round is context, not a substitute for current validation.'
)
B_SCORE_PRIORITY_MESSAGE = (
    'Return exactly {"selection":"candidate"} or {"selection":"parent"}. '
    'For this B score-priority candidate, choose candidate if current_metric_improved and selection_guard.passes '
    'are both true, unless the measurements contradict the current stage. Otherwise choose parent. '
    'The measured near_failure_p90 and risk_passes stay reported and may show a tradeoff. '
    'The B score-priority guard separately compares both fixed validation halves and overall RMSE. '
    'History is context only.'
)


def current_metric_improved(parent, candidate, direction):
    if parent is None or candidate is None:
        return None
    improvement = candidate - parent if direction == "higher" else parent - candidate
    return improvement > 1e-9


def compact_message(evidence):
    improved = current_metric_improved(evidence["parent_value"], evidence["candidate_value"],
                                       evidence["direction"])
    summary = dict(evidence, current_metric_improved=improved)
    system = B_SCORE_PRIORITY_MESSAGE if evidence.get("selection_guard", {}).get("kind") == "score_priority" else SYSTEM_MESSAGE
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(summary, ensure_ascii=False,
                                                   allow_nan=False, separators=(",", ":"))}]
