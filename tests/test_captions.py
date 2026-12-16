"""HyperFrames caption filling: pure string work, no Node needed."""

import json
import re

import pytest

from motion.hyperframes import HyperframesError, fill_component, group_words

COMPONENT = """<html><body>
<div id="root" data-composition-id="caption-x" data-start="0" data-duration="8"
     data-fps="30" data-width="1920" data-height="1080">
  <div id="c"></div>
</div>
<script>
  var DURATION = 8;
  var WORDS = [
    { text: "Every", start: 0.0, end: 0.3 },
    { text: "frame.", start: 0.3, end: 0.6 },
  ];
  var RAW_GROUPS = [
    [0, 1],
  ];
</script></body></html>"""

WORDS = [
    {"text": "Lights", "start": 0.2, "end": 0.5},
    {"text": "out", "start": 0.5, "end": 0.7},
    {"text": "and", "start": 0.7, "end": 0.8},
    {"text": "away", "start": 0.8, "end": 1.1},
    {"text": "we", "start": 1.6, "end": 1.7},
    {"text": "go!", "start": 1.7, "end": 2.0},
]


def test_group_words_breaks_on_limit_pause_and_punctuation():
    assert group_words(WORDS) == [[0, 2], [3, 3], [4, 5]]


def test_fill_component_swaps_words_groups_length_and_adds_video():
    html = fill_component(COMPONENT, WORDS, duration=12.5, width=1920, height=1080, fps=25)
    words = json.loads(re.search(r"var WORDS = (\[.*?\]);", html).group(1))
    assert [w["text"] for w in words] == ["Lights", "out", "and", "away", "we", "go!"]
    assert json.loads(re.search(r"var RAW_GROUPS = (\[.*?\]);", html, re.S).group(1)) == [[0, 2], [3, 3], [4, 5]]
    assert "Every" not in html
    assert 'data-duration="12.500"' in html and "var DURATION = 12.500" in html
    assert 'data-fps="25"' in html
    # the edit sits inside the composition root, behind the captions
    assert html.index('data-composition-id') < html.index('id="hf-base"') < html.index('id="c"')


def test_fill_component_resizes_for_portrait():
    html = fill_component(COMPONENT, WORDS, duration=5, width=1080, height=1920, fps=30)
    assert 'data-width="1080" data-height="1920"' in html


def test_fill_component_rejects_unknown_shape():
    with pytest.raises(HyperframesError):
        fill_component("<div data-composition-id='x'></div>", WORDS, duration=1, width=1920, height=1080, fps=30)
