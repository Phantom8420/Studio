import numpy as np

from autoedit.__main__ import parse_task, retime_plan
from autoedit.plan import EditPlan, Overlay, Panel, Query, Slot, Title, retime
from autoedit.recipe import build
from autoedit.reference import letter_count, panel_edges, pick_word, white_flash, whip


def test_plan_roundtrip(tmp_path):
    plan = EditPlan(10.0, subject="max verstappen", letterbox=130,
                    slots=[Slot(0, 1, Query(embedding=[0.1, 0.2]), cut=np.bool_(True), src="a.mp4", src_in=2.5)],
                    panels=[Panel(1, 2, 0, 130, 640, 820, "up", Query(text="x"))],
                    titles=[Title("MAX", 0, 5)], overlays=[Overlay("mark", 0, 1)])
    plan.save(tmp_path / "p.json")
    back = EditPlan.load(tmp_path / "p.json")
    assert back.slots[0].cut is True and back.slots[0].query.embedding == [0.1, 0.2]
    assert back.panels[0].query.text == "x" and back.titles[0].text == "MAX"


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
    assert parse_task("make a 20s max verstappen edit") == ("max verstappen", 20.0)
    assert parse_task("create an epic lewis hamilton tribute") == ("epic lewis hamilton", None)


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
