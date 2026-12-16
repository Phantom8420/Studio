import numpy as np
import pytest

from autoedit.__main__ import parse_task, retime_plan
from autoedit.commentary import pick, place, score
from autoedit.compose import duck_filter
from autoedit.plan import EditPlan, Overlay, Panel, Query, Slot, Title, Voice, retime
from autoedit.recipe import build
from autoedit.reference import letter_count, panel_edges, pick_word, white_flash, whip


def test_plan_roundtrip(tmp_path):
    plan = EditPlan(10.0, subject="max verstappen", letterbox=130,
                    slots=[Slot(0, 1, Query(embedding=[0.1, 0.2]), cut=np.bool_(True), src="a.mp4", src_in=2.5)],
                    panels=[Panel(1, 2, 0, 130, 640, 820, "up", Query(text="x"))],
                    titles=[Title("MAX", 0, 5)], overlays=[Overlay("mark", 0, 1)],
                    voices=[Voice(0.3, 2.0, "a.mp4", 12.0, "what a move")])
    plan.save(tmp_path / "p.json")
    back = EditPlan.load(tmp_path / "p.json")
    assert back.slots[0].cut is True and back.slots[0].query.embedding == [0.1, 0.2]
    assert back.panels[0].query.text == "x" and back.titles[0].text == "MAX"
    assert back.voices == plan.voices


def test_retime_maps_between_grids_and_extrapolates():
    src = [0.0, 0.5, 1.0, 1.5]
    dst = [0.0, 0.4, 0.8, 1.2]
    assert abs(retime(0.75, src, dst) - 0.6) < 1e-9
    assert abs(retime(2.0, src, dst) - 1.6) < 1e-9


def test_retime_plan_moves_everything():
    p = EditPlan(1.5, slots=[Slot(0.5, 1.0)], titles=[Title("A", 0, 1.5)])
    q = retime_plan(p, [0.0, 0.5, 1.0, 1.5], [0.0, 1.0, 2.0, 3.0])
    assert (q.slots[0].start, q.slots[0].end, q.titles[0].end, q.duration) == (1.0, 2.0, 3.0, 3.0)


def test_parse_task():
    assert parse_task("make a 20s max verstappen edit") == ("max verstappen", 20.0, False)
    assert parse_task("create an epic lewis hamilton tribute") == ("epic lewis hamilton", None, False)
    assert parse_task("make a 20s max verstappen edit with commentary") == ("max verstappen", 20.0, True)
    assert parse_task("add commentary to a david miller edit") == ("david miller", None, True)


def test_parse_task_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="slow motion"):
        parse_task("make a max verstappen edit with slow motion")


def test_commentary_scoring_and_picking():
    seg = lambda t, a, b, c=0.9: {"text": t, "start": a, "end": b, "conf": c}  # noqa: E731
    hype = seg("Max Verstappen is the world champion!", 10, 13)
    assert score(hype, "max verstappen") > score(seg("Verstappen pits", 0, 2), "max verstappen") > 0
    assert score(seg("and the weather is fine today", 0, 3), "max verstappen") == 0
    assert score(seg("it's going the way of Max for Stappen", 0, 3), "max verstappen") >= 4 * 0.9   # misheard surname
    assert score(seg("Maximum attack from Hamilton", 0, 3), "max verstappen") == 0
    assert score(seg("Verstappen wins", 0, 0.5), "max verstappen") == 0           # too short
    assert score(seg("Verstappen wins", 0, 7), "max verstappen") == 0             # too long
    assert score(seg("Verstappen wins", 0, 3, 0.2), "max verstappen") == 0        # mumbled
    cands = [(score(s, "max verstappen"), "a.mp4", s) for s in
             (hype, dict(hype), seg("What a move from Verstappen", 1, 3), seg("lap 12", 0, 2))]
    lines = pick(cands)
    assert [s["text"] for _, s in lines] == ["Max Verstappen is the world champion!", "What a move from Verstappen"]


def test_commentary_placement_intro_and_drop_without_overlap():
    plan = EditPlan(20.0, titles=[Title("MAX", 2, 8), Title("MAX", 15, 20)])
    seg = lambda a, b: {"text": "x", "start": a, "end": b}  # noqa: E731
    v = place(plan, [("a", seg(0, 3)), ("b", seg(5, 7))])
    assert (v[0].start, v[1].end) == (0.3, 15.0) and v[1].start >= v[0].end
    short = EditPlan(4.0, titles=[Title("MAX", 2.0, 4.0)])
    v = place(short, [("a", seg(0, 3)), ("b", seg(5, 7))])
    assert len(v) == 1 and v[0].end <= 4.0                                         # no room for a second line


def test_duck_filter_mentions_every_voice():
    f = duck_filter([Voice(0.3, 2.0, "a", 0), Voice(10, 12, "b", 0)])
    assert "[1:a]" in f and "[2:a]" in f and "amix=inputs=3" in f and "adelay=10000|10000" in f


def test_title_word_from_letter_count():
    m = np.zeros((20, 60), bool)
    for x in (2, 12, 22):          # three separate glyph columns
        m[:, x:x + 6] = True
    assert letter_count(m) == 3
    assert pick_word(["MAX", "VERSTAPPEN"], 3) == "MAX"
    assert pick_word(["MAX", "VERSTAPPEN"], 9) == "VERSTAPPEN"


def test_panel_seam_found_and_title_strokes_ignored():
    f = np.zeros((180, 320, 3), np.uint8)
    f[:, :160] = 30
    f[:, 160:] = 220
    assert panel_edges(f, 0) and abs(panel_edges(f, 0)[0] - 159) <= 2
    title = np.zeros((180, 320), bool)
    title[:, 155:165] = True
    assert panel_edges(f, 0, title) == []


def test_flash_and_whip_detectors():
    white = np.full((180, 320, 3), 255, np.uint8)
    assert white_flash(white)
    stripes = np.zeros((180, 320, 3), np.uint8)
    stripes[::2] = 200            # horizontal lines: vertical detail only, like a horizontal blur
    assert whip(stripes)
    assert not whip(stripes.transpose(1, 0, 2)[:180, :320])


def test_recipe_covers_the_whole_track():
    beats = [0.1 + i * 0.4 for i in range(60)]
    plan = build("max verstappen", beats, 22.0)
    starts = sorted(s.start for s in plan.slots)
    assert starts[0] == plan.overlays[0].end          # footage begins where the intro card ends
    ends = sorted(s.end for s in plan.slots)
    assert abs(ends[-1] - plan.duration) < 1e-6
    assert [t.text for t in plan.titles] == ["MAX", "VERSTAPPEN", "MAX"]
    assert any(s.flash for s in plan.slots) and any(s.cut for s in plan.slots) and plan.panels
    for a, b in zip(sorted(plan.slots, key=lambda s: s.start), sorted(plan.slots, key=lambda s: s.start)[1:]):
        assert b.start >= a.end - 1e-6                # no overlapping slots


def test_music_window_finds_the_drop_and_tempo_fit():
    from autoedit.music import mood, tempo_fit, window

    beats = [i * 0.5 for i in range(120)]                    # 120 bpm, 60 s
    strength = [0.9 if 30 <= b < 52 else 0.1 for b in beats]   # loud from 30 s
    offset, score = window(beats, strength, 20.0)
    assert offset == 30.0 and score > 0.9
    assert window(beats[:20], strength[:20], 20.0) == (0.0, 0.0)   # too short: no window
    assert tempo_fit(70) == 1.0 and tempo_fit(140) == 1.0 and tempo_fit(95) == 0.5
    assert tempo_fit(95, 60, 110) == 1.0
    assert mood("a lewis hamilton retirement tribute")[0] == "emotional cinematic"
    assert mood("make a 20s max verstappen edit")[0] == "energetic electronic"
