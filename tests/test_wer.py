import pytest


@pytest.mark.parametrize(
    "truth, hypothesis, expected_wer",
    [("你   好", "你", 50.0), ("one two", "one three four", 100.0)],
)
def test_weighted_wer_matches_single_utterance(truth, hypothesis, expected_wer):
    pytest.importorskip("jiwer")
    from omnivoice.eval.wer.common import log_metrics, process_one

    result = process_one(hypothesis, truth, str)
    assert result["word_num"] == 2
    weighted = log_metrics(
        None,
        "Overall",
        [result["insertions"]],
        [result["deletions"]],
        [result["substitutions"]],
        result["word_num"],
    )
    assert weighted == result["wer"] * 100 == expected_wer
