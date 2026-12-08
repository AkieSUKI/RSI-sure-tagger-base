"""Interpret frozen READ comparisons on exactly the same final-round hypotheses."""


def compare(audit, candidate):
    modes = audit["frozen_feature_ablations"]
    methods = {
        "rsi": audit["base"],
        "base_features": modes["base_features"],
        "sonar": modes["sonar"],
        "read": modes["read"],
        "sonar_read": modes["sonar_read"],
        "frozen_router": audit["selected"],
        "candidate_read": candidate["selected"],
    }
    metrics = ("S", "D", "I", "reference_words", "corpus_wer", "macro_wer")
    if candidate["rows"] != audit["items"] or any(
        audit["selected"][key] != candidate["router"][key] for key in metrics
    ):
        raise ValueError("Candidate READ and expert evaluation have different frozen router baselines")

    contrasts = []
    for baseline, variant in (
        ("rsi", "sonar"), ("rsi", "read"), ("rsi", "sonar_read"),
        ("base_features", "read"), ("sonar", "sonar_read"),
        ("frozen_router", "candidate_read"),
    ):
        before, after = methods[baseline], methods[variant]
        if before["reference_words"] != after["reference_words"]:
            raise ValueError("Paired WER comparisons require the same reference words")
        corpus = 100 * (after["corpus_wer"] - before["corpus_wer"])
        macro = 100 * (after["macro_wer"] - before["macro_wer"])
        if corpus < 0 and macro < 0:
            outcome = "both_lower"
        elif corpus == 0 and macro == 0:
            outcome = "unchanged"
        elif corpus < 0 or macro < 0:
            outcome = "only_corpus_lower" if corpus < 0 else "only_macro_lower"
        else:
            outcome = "neither_lower"
        contrasts.append(dict(baseline=baseline, variant=variant, corpus_delta_pp=corpus,
                              macro_delta_pp=macro, outcome=outcome))

    return dict(rows=audit["items"], candidate_threshold=candidate["threshold"],
                methods={name: {k: result[k] for k in metrics} for name, result in methods.items()},
                contrasts=contrasts)
