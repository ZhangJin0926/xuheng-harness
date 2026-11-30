"""Build compact Qwen review messages from measured round evidence."""

import json


SYSTEM_MESSAGE = (
    'Return exactly {"selection":"candidate"} or {"selection":"parent"}. '
    'current_metric_improved is computed from comparable validation at the 1e-9 cutoff. '
    'If it is not true or risk_passes is not true, choose parent. '
    'If both are true, choose candidate unless comparable evidence shows a regression. '
    'History from a different round is context, not a substitute for current validation.'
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
    return [{"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": json.dumps(summary, ensure_ascii=False,
                                                   allow_nan=False, separators=(",", ":"))}]
