"""Exercise chunk scheduling and prompt reuse without loading model weights."""

from types import SimpleNamespace

import pytest
import torch

from omnivoice import OmniVoice, VoiceClonePrompt
from omnivoice.utils.duration import RuleDurationEstimator


SENTENCE = "The sun had almost set."


class _TimingModel(OmniVoice):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.audio_tokenizer = SimpleNamespace(config=SimpleNamespace(frame_rate=25))
        self.text_tokenizer = object()
        self.duration_estimator = SimpleNamespace(estimate_duration=self._estimate)
        self.batches = []

    @staticmethod
    def _estimate(text, ref_text, ref_duration):
        # Each sentence takes 100 frames, or inherits the supplied prompt's pace.
        frames = ref_duration if ref_text == SENTENCE else 100
        return text.count(SENTENCE) * frames

    def _generate_iterative(self, task, gen_config):
        self.batches.append(task)
        return [torch.empty(1, n) for n in task.target_lens]

    def _decode_and_post_process(self, tokens, rms, gen_config):
        return tokens


def test_chunked_speed_and_duration_without_reference():
    model = _TimingModel()
    fast, short, fixed = model.generate(
        text=[SENTENCE * 2, SENTENCE, SENTENCE * 3],
        speed=[2.0, 4.0, 0.5],
        duration=[None, None, 18.0],
        audio_chunk_threshold=2.0,
        audio_chunk_duration=2.0,
    )

    assert short.size(-1) == 25
    assert [chunk.size(-1) for chunk in fast] == [50, 50]
    # The 18-second override takes precedence over 0.5x speed.
    assert [chunk.size(-1) for chunk in fixed] == [150, 150, 150]
    # Later chunks still use the first chunk of their own item for conditioning.
    assert model.batches[-2].ref_audio_tokens[0] is fast[0]
    assert model.batches[-1].ref_audio_tokens[0] is fixed[0]


def test_chunked_speed_with_reference():
    model = _TimingModel()
    prompt = VoiceClonePrompt(torch.empty(1, 120), SENTENCE, 0.1)
    (chunks,) = model.generate(
        text=SENTENCE * 2,
        voice_clone_prompt=prompt,
        speed=2.0,
        audio_chunk_threshold=2.0,
        audio_chunk_duration=2.0,
    )
    assert [chunk.size(-1) for chunk in chunks] == [60, 60]


def test_fixed_duration_with_a_short_final_chunk():
    model = _TimingModel()
    model.duration_estimator = RuleDurationEstimator()
    sentence = "The sun had almost set when we finally reached the old stone bridge."
    text = sentence * 2 + " Hi!"
    estimated, short, fixed = model.generate(
        text=[text, "Hi!", text],
        duration=[None, None, 8.0],
        audio_chunk_threshold=6.0,
        audio_chunk_duration=4.0,
    )

    # The estimator boosts short chunks. Only an explicit duration should
    # redistribute the available frames to compensate for that boost.
    assert estimated[-1].size(-1) == short.size(-1)
    first, second, tail = [chunk.size(-1) for chunk in fixed]
    assert first + second + tail == 8 * 25
    assert abs(first - second) <= 1
    assert 0 < tail < first


def test_tight_frame_budget_keeps_both_items_in_batch():
    model = _TimingModel()
    normal, tight = model.generate(
        text=[SENTENCE, "Hi!Hi!Hi!"],
        duration=[1.0, 0.08],
        audio_chunk_threshold=0.04,
        audio_chunk_duration=0.04,
    )
    assert sum(t.size(-1) for t in normal) == 25
    assert sum(t.size(-1) for t in tight) == 2
    assert "".join(batch.texts[-1] for batch in model.batches) == "Hi!Hi!Hi!"


@pytest.mark.parametrize("text", ["", "  "])
def test_blank_chunked_input_fails_before_sampling(text):
    model = _TimingModel()
    with pytest.raises(ValueError, match="non-empty text"):
        model.generate(text=text, duration=40.0)
    assert not model.batches
