"""Plate rules and passage/voting logic (pure, no I/O)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anpr.logic import plates  # noqa: E402
from anpr.logic.passage import (INVALID_TEXT, LOW_CONFIDENCE, NO_CONSENSUS, NOPLATE, TOO_LATE,  # noqa: E402
                                Config, Decide, Delete, Fail, ImageResult, PassageTracker, Read)

T0 = 1795700000.0


# ---- plate rules -------------------------------------------------------------------------

@pytest.mark.parametrize("raw,norm", [("koo 990", "KOO990"), ("FM-5463", "FM5463"), (None, ""),
                                      ("ab.12_3", "AB123")])
def test_normalize(raw, norm):
    assert plates.normalize(raw) == norm


@pytest.mark.parametrize("text,ok", [("AB", True), ("KOO990", True), ("A", False), ("ABCDEFGHIJK", False),
                                     ("AB_C", False), ("", False), ("ab12", False)])
def test_is_valid(text, ok):
    assert plates.is_valid(text) == ok


@pytest.mark.parametrize("text,country,prob,expected", [
    ("K00990", "LT", 0.9, "KOO990"),   # digits in letter positions
    ("MPD495", "LT", 0.9, "MPD495"),   # D is a letter: not corrected (the vote must handle it)
    ("MPO4B5", "LT", 0.9, "MPO485"),   # B in a digit slot -> 8
    ("8GZ396", "LT", 0.9, "BGZ396"),
    ("K00990", "LT", 0.4, "K00990"),   # not sure it is Lithuanian
    ("K00990", "LV", 0.9, "K00990"),   # other country: exact
    ("KOO99", "LT", 0.9, "KOO99"),     # not 6 chars
    ("KO7X90", "LT", 0.9, "KO7X90"),   # cannot be made to fit ABC123 -> original
])
def test_lithuanian_fix(text, country, prob, expected):
    assert plates.lithuanian_fix(text, country, prob) == expected


def test_format_warning():
    assert plates.format_warning("KOO990", "LT") is None
    assert plates.format_warning("123ABC", "EE") is None
    assert plates.format_warning("ABCDEFG", "EE") == "123ABC"
    assert plates.format_warning("ANYTHING", "DE") is None  # no rule -> no warning


# ---- passage tracker -------------------------------------------------------------------------

def rd(text, conf=0.99, det=0.9, country="LT", text_ok=None):
    return Read(text, conf, det, country, 0.99, text_ok=plates.is_valid(text) if text_ok is None else text_ok)


class Feeder(object):
    """Feeds images at a fixed fps with processing time == capture time (+lag)."""

    def __init__(self, tracker, fps=5.0, t0=T0, lag=0.1):
        self.t, self.fps, self.lag, self.tr, self.n = t0, fps, lag, tracker, 0
        self.actions = []

    def img(self, *reads):
        self.n += 1
        ir = ImageResult("img%03d.jpg" % self.n, self.t, reads)
        acts = self.tr.feed(ir, self.t + self.lag)
        self.t += 1.0 / self.fps
        self.actions += acts
        return acts

    def wait(self, seconds):
        self.t += seconds
        acts = self.tr.tick(self.t)
        self.actions += acts
        return acts

    def of(self, cls):
        return [a for a in self.actions if isinstance(a, cls)]


def test_still_photo_decides_on_third_read_in_under_a_second():
    f = Feeder(PassageTracker())
    assert not f.img(rd("KOO990")) or not f.of(Decide)
    f.img(rd("KOO990"))
    acts = f.img(rd("KOO990"))
    dec = [a for a in acts if isinstance(a, Decide)]
    assert len(dec) == 1 and dec[0].text == "KOO990" and dec[0].votes == 3
    assert dec[0].image.ts - T0 < 1.0
    # more frames of the same photo: no new decision, no failure when the passage ends
    for _ in range(10):
        f.img(rd("KOO990"))
    f.wait(2.0)
    assert len(f.of(Decide)) == 1 and not f.of(Fail)


def test_every_image_is_deleted_exactly_once():
    f = Feeder(PassageTracker())
    for _ in range(8):
        f.img(rd("KOO990"))
    f.img()  # no plate
    f.wait(3.0)
    deleted = [a.path for a in f.of(Delete)]
    assert sorted(deleted) == sorted(set(deleted))
    assert len(deleted) == 9


def test_low_confidence_reads_do_not_vote():
    f = Feeder(PassageTracker())
    for _ in range(6):
        f.img(rd("FM5463", conf=0.5))
    f.wait(2.0)
    assert not f.of(Decide)
    fails = f.of(Fail)
    assert len(fails) == 1 and fails[0].reason == LOW_CONFIDENCE and fails[0].guess == "FM5463"


def test_no_consensus_failure_keeps_best_image():
    f = Feeder(PassageTracker())
    f.img(rd("FM5463", det=0.5))
    f.img(rd("EM5463", det=0.95))   # best image (score .94)
    f.img(rd("FM5463", det=0.6))
    f.img(rd("EM5463", det=0.6))
    f.wait(2.0)
    fail = f.of(Fail)[0]
    assert fail.reason == NO_CONSENSUS and fail.image.path == "img002.jpg"
    assert "img002.jpg" not in [a.path for a in f.of(Delete)]  # archived, not deleted


def test_invalid_text_failure():
    f = Feeder(PassageTracker())
    for _ in range(4):
        f.img(rd("AB_C"))
    f.wait(2.0)
    assert f.of(Fail)[0].reason == INVALID_TEXT


def test_majority_with_some_misreads_still_decides():
    f = Feeder(PassageTracker())
    seq = ["FM5463", "EM5463", "FM5463", "FM5463"]
    for t in seq:
        f.img(rd(t))
    dec = f.of(Decide)
    assert len(dec) == 1 and dec[0].text == "FM5463" and dec[0].votes == 3 and dec[0].total_valid == 4


def test_split_votes_below_consensus_do_not_decide():
    f = Feeder(PassageTracker(Config(consensus=0.6)))
    for t in ["AAA111", "BBB222", "CCC333"] * 3:   # 33% each
        f.img(rd(t))
    assert not f.of(Decide)


def test_misreads_of_decided_plate_never_make_a_second_decision():
    """Real block FM5463: ~16% of frames read EM5463 with high confidence."""
    f = Feeder(PassageTracker())
    seq = (["FM5463"] * 5 + ["EM5463"]) * 8
    for t in seq:
        f.img(rd(t))
    assert [d.text for d in f.of(Decide)] == ["FM5463"]


@pytest.mark.parametrize("first_frames", [4, 25])
def test_photo_swapped_without_pause_gives_second_decision(first_frames):
    f = Feeder(PassageTracker())
    for _ in range(first_frames):
        f.img(rd("KOO990"))
    swap_t = f.t
    for _ in range(10):
        f.img(rd("GMZ396"))
    decs = f.of(Decide)
    assert [d.text for d in decs] == ["KOO990", "GMZ396"]
    # the new photo dominates the last 2 s after ~6 frames (1.2 s at 5 fps)
    assert decs[1].image.ts - swap_t <= 1.5


def test_cooldown_blocks_repeat_and_does_not_fail():
    f = Feeder(PassageTracker(Config(cooldown_s=10)))
    for _ in range(3):
        f.img(rd("KOO990"))
    f.wait(2.0)                      # passage 1 ends
    for _ in range(5):               # same plate again 2.6 s later
        f.img(rd("KOO990"))
    f.wait(2.0)
    assert len(f.of(Decide)) == 1 and not f.of(Fail)
    f.wait(10.0)
    for _ in range(3):               # after the cooldown: decides again
        f.img(rd("KOO990"))
    assert len(f.of(Decide)) == 2


def test_gap_splits_passages():
    f = Feeder(PassageTracker())
    f.img(rd("AAA111"))
    f.img(rd("AAA111"))
    f.wait(2.0)                      # > 1.5 s without detections
    f.img(rd("AAA111"))
    assert not f.of(Decide)          # 2 + 1 reads in different passages
    assert len(f.of(Fail)) == 1      # first passage failed (no consensus? only 2 valid reads)
    assert f.of(Fail)[0].reason == NO_CONSENSUS


def test_passage_max_length():
    tr = PassageTracker(Config(max_s=15.0))
    f = Feeder(tr, fps=1.0)
    for i in range(17):              # three rotating texts never reach consensus
        f.img(rd(["AAA111", "BBB222", "CCC333"][i % 3]))
    assert len(f.of(Fail)) == 1      # closed at 15 s, new passage started


def test_stale_images_never_decide():
    tr = PassageTracker()
    now = T0 + 600                   # processed 10 minutes after capture (after a restart)
    acts = []
    for i in range(5):
        acts += tr.feed(ImageResult("old%d.jpg" % i, T0 + i * 0.2, [rd("KOO990")]), now)
    acts += tr.tick(now)
    assert not [a for a in acts if isinstance(a, Decide)]
    fails = [a for a in acts if isinstance(a, Fail)]
    assert [a.reason for a in fails] == [TOO_LATE] and fails[0].guess == "KOO990"


def test_images_without_plates_are_deleted_and_noplate_is_off_by_default():
    f = Feeder(PassageTracker())
    for _ in range(30):
        f.img()
    assert len(f.of(Delete)) == 30 and not f.of(Fail)


def test_noplate_archives_at_most_one_per_minute():
    f = Feeder(PassageTracker(Config(noplate=True)))
    for _ in range(5 * 70):          # 70 s of movement without plates at 5 fps
        f.img()
    fails = f.of(Fail)
    assert [x.reason for x in fails] == [NOPLATE, NOPLATE]
    assert len(f.of(Delete)) == 5 * 70 - 2


def test_decision_reports_country_and_best_read():
    f = Feeder(PassageTracker())
    f.img(Read("FM5463", 0.9, 0.5, "LV", 0.8))
    f.img(Read("FM5463", 0.99, 0.95, "LV", 0.97))
    f.img(Read("FM5463", 0.95, 0.7, "LT", 0.6))
    d = f.of(Decide)[0]
    assert d.country == "LV" and abs(d.country_prob - 0.97) < 1e-9
    assert abs(d.best.det_score - 0.95) < 1e-9
