"""Passages, voting and image lifecycle decisions (docs/DESIGN.md 7.3 and 7.4).

Pure logic: `PassageTracker.feed()` / `tick()` return actions; the recognizer service
executes them (delete files, record decisions, archive failures). Times are epoch seconds:
`ts` is the capture time from the file name, `now` the wall clock at processing time.

Rules
* A passage is a run of images with >= 1 detected plate. It ends after `gap_s` seconds
  (capture time) without detections, or `max_s` seconds after it started.
* A read is valid when its text is valid and its confidence >= `min_conf`.
* Decision: a text with >= `k` valid reads that is >= `consensus` of the valid reads still
  in play (texts already decided in this passage are taken out of the pool, so a second
  photo shown without a pause can be decided too). A second decision in the same passage
  also needs >= `consensus` of all valid reads of the last `recent_s` seconds, so occasional
  misreads of the plate already decided (e.g. F read as E) never become a decision.
* Cooldown: a text decided less than `cooldown_s` ago does not decide again; reaching
  consensus inside the cooldown just locks the text (no event, no failure).
* Stale images (now - ts > `stale_s`) never trigger decisions; they only feed failures.
* Files: only the best image of the open passage stays on disk (for a possible failure);
  every other image is deleted as soon as it is processed.
"""
from collections import Counter

LOW_CONFIDENCE, NO_CONSENSUS, INVALID_TEXT, NOPLATE = "low_confidence", "no_consensus", "invalid_text", "noplate"
TOO_LATE = "too_late"  # the reads agreed, but the images were already too old to decide


class Read(object):
    """One plate read on one image, after normalisation/correction."""
    __slots__ = ("text", "raw_text", "conf", "country", "country_prob", "det_score", "box", "crop",
                 "text_ok")

    def __init__(self, text, conf, det_score, country="", country_prob=0.0, raw_text=None, box=None,
                 crop=None, text_ok=True):
        self.text, self.conf, self.det_score = text, float(conf), float(det_score)
        self.country, self.country_prob = country or "", float(country_prob or 0.0)
        self.raw_text = raw_text if raw_text is not None else text
        self.box, self.crop, self.text_ok = box, crop, text_ok

    @property
    def score(self):
        return self.det_score * self.conf

    def as_dict(self):
        return {"text": self.text, "raw_text": self.raw_text, "conf": round(self.conf, 4),
                "country": self.country, "country_prob": round(self.country_prob, 4),
                "det_score": round(self.det_score, 4), "box": list(self.box) if self.box else None,
                "text_ok": self.text_ok}


class ImageResult(object):
    __slots__ = ("path", "ts", "reads")

    def __init__(self, path, ts, reads):
        self.path, self.ts, self.reads = path, ts, list(reads)

    @property
    def score(self):
        return max([r.score for r in self.reads] or [0.0])

    @property
    def best_read(self):
        return max(self.reads, key=lambda r: r.score) if self.reads else None


# ---- actions -----------------------------------------------------------------------------

class Delete(object):
    def __init__(self, path):
        self.path = path

    def __repr__(self):
        return "Delete(%s)" % self.path


class Decide(object):
    """Consensus reached for `text`. `best` is the best read of that text (has the crop)."""

    def __init__(self, text, votes, total_valid, best, image, passage_start, country, country_prob):
        self.text, self.votes, self.total_valid = text, votes, total_valid
        self.best, self.image, self.passage_start = best, image, passage_start
        self.country, self.country_prob = country, country_prob

    def __repr__(self):
        return "Decide(%s votes=%d/%d)" % (self.text, self.votes, self.total_valid)


class Fail(object):
    """Passage ended without decision: archive `image` (the best one) for review."""

    def __init__(self, reason, image, guess, guess_country, reads):
        self.reason, self.image, self.guess, self.guess_country = reason, image, guess, guess_country
        self.reads = reads  # list of (ts, Read) for the JSON next to the archived image

    def __repr__(self):
        return "Fail(%s guess=%s %s)" % (self.reason, self.guess, self.image.path)


class Config(object):
    def __init__(self, min_conf=0.60, k=3, consensus=0.60, gap_s=1.5, max_s=15.0, cooldown_s=10.0,
                 stale_s=None, recent_s=2.0, noplate=False, noplate_run_s=3.0, noplate_gap_s=1.0, noplate_every_s=60.0):
        self.min_conf, self.k, self.consensus = float(min_conf), int(k), float(consensus)
        self.gap_s, self.max_s, self.cooldown_s = float(gap_s), float(max_s), float(cooldown_s)
        self.stale_s = float(stale_s if stale_s is not None else max_s)
        self.recent_s = float(recent_s)
        self.noplate, self.noplate_run_s = bool(noplate), float(noplate_run_s)
        self.noplate_gap_s, self.noplate_every_s = float(noplate_gap_s), float(noplate_every_s)

    @classmethod
    def from_settings(cls, s):
        return cls(min_conf=s["recognition.min_ocr_conf"], k=s["recognition.votes_k"],
                   consensus=s["recognition.consensus"], gap_s=s["recognition.passage_gap_s"],
                   max_s=s["recognition.passage_max_s"], cooldown_s=s["recognition.cooldown_s"],
                   noplate=s["recognition.noplate_enabled"])


class Passage(object):
    def __init__(self, start_ts):
        self.start_ts = start_ts
        self.last_det_ts = start_ts
        self.best = None            # ImageResult kept on disk
        self.reads = []             # (ts, Read) for every read
        self.valid = []             # (ts, Read) valid reads
        self.decided = set()        # texts decided or locked in this passage
        self.had_decision = False   # an event was emitted (or a cooldown lock): success
        self.too_late = False       # a consensus was reached only on stale images


class PassageTracker(object):
    def __init__(self, config=None):
        self.cfg = config or Config()
        self.passage = None
        self.last_decision = {}     # text -> capture ts of last decision
        self._noplate_run = None    # (start_ts, last_ts) of a run of images without plates
        self._noplate_last = None

    # ---- public API ----------------------------------------------------------------------
    def feed(self, img, now):
        """Process one image result. Returns a list of actions."""
        actions = []
        p = self.passage
        if p is not None and (img.ts - p.last_det_ts > self.cfg.gap_s or
                              (img.reads and img.ts - p.start_ts > self.cfg.max_s)):
            actions += self._close()
            p = None
        if not img.reads:
            actions += self._no_detection(img, p)
            return actions
        self._noplate_run = None
        if p is None:
            p = self.passage = Passage(img.ts)
        p.last_det_ts = img.ts
        for r in img.reads:
            p.reads.append((img.ts, r))
            if r.text_ok and r.conf >= self.cfg.min_conf:
                p.valid.append((img.ts, r))
        # keep only the best image of the passage on disk
        if p.best is None or img.score > p.best.score:
            if p.best is not None:
                actions.append(Delete(p.best.path))
            p.best = img
        else:
            actions.append(Delete(img.path))
        fresh = now - img.ts <= self.cfg.stale_s
        actions += self._evaluate(img, fresh)
        return actions

    def tick(self, now):
        """Close the open passage when no image arrived for gap_s (call periodically)."""
        p = self.passage
        if p is not None and now - p.last_det_ts > self.cfg.gap_s:
            return self._close()
        return []

    def flush(self):
        """Close everything (shutdown)."""
        return self._close() if self.passage is not None else []

    # ---- internals -----------------------------------------------------------------------
    def _no_detection(self, img, p):
        actions = []
        if p is None and self.cfg.noplate:
            act = self._noplate(img)
            if act is not None:
                return [act]
        actions.append(Delete(img.path))
        return actions

    def _noplate(self, img):
        run = self._noplate_run
        if run is None or img.ts - run[1] > self.cfg.noplate_gap_s:
            self._noplate_run = (img.ts, img.ts)
            return None
        self._noplate_run = (run[0], img.ts)
        if img.ts - run[0] < self.cfg.noplate_run_s:
            return None
        if self._noplate_last is not None and img.ts - self._noplate_last < self.cfg.noplate_every_s:
            return None
        self._noplate_last = img.ts
        return Fail(NOPLATE, img, "", "", [])

    def _evaluate(self, img, fresh):
        p = self.passage
        pool = [r for _, r in p.valid if r.text not in p.decided]
        if len(pool) < self.cfg.k:
            return []
        text, votes = Counter(r.text for r in pool).most_common(1)[0]
        if votes < self.cfg.k or float(votes) / len(pool) < self.cfg.consensus:
            return []
        if not fresh:
            p.too_late = True
            return []  # stale images never decide
        if p.decided:
            recent = [r.text for ts, r in p.valid if ts >= img.ts - self.cfg.recent_s]
            if float(recent.count(text)) / len(recent) < self.cfg.consensus:
                return []
        p.decided.add(text)
        p.had_decision = True
        last = self.last_decision.get(text)
        if last is not None and img.ts - last < self.cfg.cooldown_s:
            return []  # locked: same car still there or shown again too soon
        self.last_decision[text] = img.ts
        of_text = [r for r in pool if r.text == text]
        best = max(of_text, key=lambda r: r.score)
        country, cprob = _country_vote(of_text)
        return [Decide(text, votes, len(pool), best, img, p.start_ts, country, cprob)]

    def _close(self):
        p, self.passage = self.passage, None
        if p is None or p.best is None:
            return []
        if p.had_decision:
            return [Delete(p.best.path)]
        if p.too_late:
            reason, pool = TOO_LATE, [r for _, r in p.valid]
        elif p.valid:
            reason, pool = NO_CONSENSUS, [r for _, r in p.valid]
        elif any(r.text_ok for _, r in p.reads):
            reason, pool = LOW_CONFIDENCE, [r for _, r in p.reads if r.text_ok]
        else:
            reason, pool = INVALID_TEXT, [r for _, r in p.reads]
        guess = Counter(r.text for r in pool if r.text).most_common(1)
        guess_text = guess[0][0] if guess else ""
        country, _ = _country_vote([r for r in pool if r.text == guess_text] or pool)
        return [Fail(reason, p.best, guess_text, country, list(p.reads))]


def _country_vote(reads):
    """Most frequent country among reads, with its best probability."""
    countries = Counter(r.country for r in reads if r.country)
    if not countries:
        return "", 0.0
    c = countries.most_common(1)[0][0]
    return c, max(r.country_prob for r in reads if r.country == c)
