"""The sixth round of registered questions -- MASTER_PLAN §5.1, §5.3, §12.7.

One question, and the last one this idea gets: does choosing by earnings
surprise make more than owning the whole list?

**Why the old final test was not used.** It could not have answered. Tried on
accounts picked at random, over the same years and before this was written:

- No account that is always in shares can pass check 11, which allows a fall of
  30%. Nine of nine failed, and still failed with 20% a year added.
- Check 4 compares four versions of one account that differ only in how many
  shares they hold. It passed a third to a half of them whatever their skill.
- The locked year is thirteen months. An idea as strong as this one seemed
  would reach a t of 3 there about one time in seven.

**What the filings had wrong.** Until this round every result filed up to
February 2025 was labelled a group's, the parent's own included, so a quarter
was often compared with the other set of accounts a year before. The idea's
earlier score, a t of 4.80, was measured on those.

They were also matched by identifier and not by company. Where a company had
changed its ticker and split later, this year's earnings were put on the new
number of shares and last year's were not, which read as a collapse before the
split had happened. And 306 companies had filings under an identifier that had
been replaced, where nothing found them. The idea is measured again with both
put right, and has to clear the marks it was registered with.

**What was looked at before it was written.** The number of filings in each
quarter, which past scores move when later prices are changed, and how invented
scores with a known amount of skill fare under these rules. Of ideas with none, 7% pass the locked year; of ideas about as strong as
this one seemed, about 55%. No return of any share chosen by its earnings was
looked at after the filings were found to be wrong.
"""

from __future__ import annotations

from apps.cli.question import question
from engine.experiments.registry import Hypothesis

__all__ = ["FAIR_QUESTION", "SIXTH_ROUND"]

#: How the statement begins, which is what ties it to its test.
FAIR_QUESTION = "Of the 200 most traded shares, the fifth with the largest earnings surprise"

SIXTH_ROUND: tuple[Hypothesis, ...] = (
    question(
        f"{FAIR_QUESTION} earns more than all 200",
        "Attention is limited in results season, when hundreds of companies report in the same "
        "week, so a change in earnings is absorbed over weeks and not on the day. The counterparty "
        "is the holder who sells into the first move, treating it as complete. The case against "
        "is that these are the 200 shares most people watch, where news is absorbed soonest.",
        "An account of ten lakh rupees holding that fifth in equal amounts, chosen again every 21 "
        "sessions, earns more after costs than the average of the list it chose from",
        {
            "first": "on the repaired filings the earlier question, 'Prices keep drifting', still "
            "meets its own marks: 21-day IC >= 0.02, t >= 3.0, net spread > 0",
            "stage_1": "to 2025-06-30, from when half the list has a score: gain over the average "
            "> 0, more than 95% of accounts whose scores are dealt at random among the same "
            "filings, and the old test's checks 2, 5, 6, 7, 8, 9 and 11 on that gain, at the "
            "marks they always had",
            "stage_2_strength_t": ">= 1.5",
            "stage_2_gain_after_costs": "> 0",
            "stage_2": "2025-07-01 to 2026-07-31, opened once and only if stage 1 passes. Strength "
            "is the 21-day IC across the exchange, as it was for the 4.80. The gain is the "
            "account's over the average, started afresh on the evening of 2025-06-30",
            "agreed": "the mark of 1.5 in place of 3, and ten lakh, by the owner on 2027-01-02",
            "then": "a paper account of its own, not real money",
        },
        {
            "any_mark_missed": "rejected, at the first stage that misses one",
            "not_judged": "checks 3 and 4, which are printed. Check 3 allows for how many ideas "
            "were tried; here that is the locked year's work, which none of them has seen",
        },
    ),
)
