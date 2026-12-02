"""Label-free selection among real Qwen edits at distinct locations."""


MARGIN = 0.02  # frozen after exploratory rows 1-100; test on rows 231-260
KEYS = ("sentence_index", "start", "end", "evidence_id")


def location_key(item):
    return tuple(item[k] for k in KEYS)


def baseline_score(qwen):
    selected = qwen.get("selected_candidate")
    if not selected:
        return None
    matching = [trial for trial in qwen.get("trials", [])
                if trial.get("status") == "valid" and
                location_key(trial) == location_key(selected)]
    if len(matching) != 1:
        raise ValueError("saved selected candidate has no unique valid trial")
    answer = matching[0].get("answer") or {}
    score = answer.get("mean_token_logprob")
    if score is not None and not isinstance(score, (float, int)):
        raise ValueError("saved mean token log probability is invalid")
    return score


def choose(qwen, trials, margin=MARGIN):
    """Return chosen full edit and metadata without consulting silver labels."""
    if margin < 0:
        raise ValueError("margin must be nonnegative")
    baseline = qwen["predicted"]["full"]
    score = baseline_score(qwen)
    eligible = [(i, trial) for i, trial in enumerate(trials)
                if trial.get("status") == "valid" and trial.get("prediction")
                and trial.get("answer") and
                isinstance(trial["answer"].get("mean_token_logprob"), (float, int))
                and trial["prediction"]["full"] != baseline]
    if not eligible:
        return baseline, {"origin": "baseline", "baseline_score": score,
                          "selected_score": score, "margin": margin,
                          "reason": "no_distinct_valid_alternative"}
    index, best = max(eligible, key=lambda pair:
                      (pair[1]["answer"]["mean_token_logprob"], -pair[0]))
    best_score = best["answer"]["mean_token_logprob"]
    if score is not None and best_score < score + margin:
        return baseline, {"origin": "baseline", "baseline_score": score,
                          "selected_score": score, "best_alternative_score": best_score,
                          "margin": margin, "reason": "insufficient_probability_gain"}
    return best["prediction"]["full"], {
        "origin": "v38_alternative", "baseline_score": score,
        "selected_score": best_score, "margin": margin,
        "selected_trial_index": index, "reason": "probability_gain"}
