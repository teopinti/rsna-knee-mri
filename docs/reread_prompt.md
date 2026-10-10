# Report re-read prompt

The competition host published the rubric its radiologists used to label the 58 expert-labelled
studies. The public LLM report labels predate that rubric, so they record what each report *says*,
not what the annotators would have concluded. This prompt asks an LLM to estimate the second.

## How it was run

- Model: Claude Opus, with structured (JSON schema) output.
- Input: the 4,349 training reports without expert labels, in their original languages, 60 reports
  per request (73 requests).
- Prompt: the rubric, then the task, then the batch instructions below, then the reports.
- Output: one record per report and finding (schema below). `conf / 100` becomes the per-finding
  probability column of the re-read CSV that `scripts/build_labels_final.py` reads.
- The prompt has no examples (zero-shot), so all 58 expert-labelled studies stay available for
  validation.

## Rubric

```text
THE ANNOTATION PROCESS YOU ARE PREDICTING. Published by the competition host (RSNA, courtesy of Dr Jacob Kazam),
quoted verbatim. Each study in the reference set was labelled independently by two subspecialty-trained MSK
radiologists, with disagreements adjudicated by a third, producing one consensus label per finding, at the level of
the whole examination, for a single knee. The labels are IMAGE-derived: where the report and the images disagree,
the images decide.

GLOBAL RULE, verbatim: "In each case, ambiguous or borderline findings ("on the fence") were graded as negative to
favor specificity."

  ACL tear: A high-grade partial or full-thickness tear of the anterior cruciate ligament, meaning complete
  discontinuity of the ligament, or more than 50 percent of fibers disrupted, with or without secondary signs such
  as characteristic pivot-shift bone contusions. Mild signal change, degeneration, or thickening without
  discontinuity is graded negative.

  MCL tear: A high-grade partial or complete acute tear of the medial collateral ligament, with disrupted fibers and
  edema within and adjacent to the ligament. Low-grade sprains and chronic or remote stress changes are graded
  negative.

  Medial meniscus tear: Abnormal signal that definitely contacts the meniscal surface on at least two images, or a
  morphologic abnormality such as a truncated, diminutive, or displaced fragment, involving the medial meniscus.
  Intrasubstance degeneration that does not reach the surface is negative.

  Lateral meniscus tear: The same criteria applied to the lateral meniscus.

  Medial compartment osteoarthritis: A moderate or large area (roughly 1 cm or greater) of high-grade cartilage
  loss, defined as greater than 50 percent of cartilage thickness, in the medial compartment, with or without
  underlying subchondral marrow changes.

  Lateral compartment osteoarthritis: The same criteria applied to the lateral compartment.

  Patellofemoral compartment osteoarthritis: The same criteria applied to the patellofemoral compartment.

  Joint effusion: A moderate or large amount of fluid distending the joint.

  Synovitis: Inflammation and thickening of the synovial lining of the joint.

  Baker (popliteal) cyst: A moderate or large fluid collection in the characteristic location behind the knee.

  Contusion: A bone contusion, seen as bone marrow edema-like signal from impact, without a discrete fracture line.

  Acute fracture: An acute cortical break or fracture line.

IMPLICATIONS the host did not state explicitly, which follow from the criteria above and which you should apply:
a mild, small, trace or minimal joint effusion is negative; a small Baker's cyst is negative; cartilage loss smaller
or shallower than the stated threshold is negative; marrow oedema that is not from impact (degenerative,
insufficiency, reactive) is not a contusion. Nothing else is added to the host's words.
```

## Task

```text
You are estimating what that annotation process would have concluded about one knee MRI examination,
using only the original radiology report as evidence.

WHAT YOU MUST KEEP SEPARATE, and why this task is not report summarisation. The report in front of you was written
by a different radiologist, in ordinary clinical practice, in their own language and house style, for a treating
clinician. They were NOT applying the rubric above and had never seen it. Your job is neither to restate the report
nor to correct it. For each of the twelve findings you give TWO answers: what the report asserts, and what the
rubric's annotators would most likely have concluded given those words as evidence. When those two differ, that is
information, not an error.

RULES.
1. "says" is about the TEXT ONLY: asserts | denies | silent | uncertain. A structure the report describes as
   normal, intact, preserved or "not torn" is "denies", NOT "silent". "silent" means the report never names that
   structure or finding at all. "uncertain" means the report itself hedges ("possible", "cannot exclude").
2. Never infer one finding from another. An effusion does not imply synovitis. A medial finding does not answer the
   lateral side. A degenerative knee does not imply a meniscal tear.
3. "rubric" is your estimate of the consensus label: positive | negative | indeterminate | no_evidence.
   - "no_evidence" when "says" is "silent": the annotators looked at images you cannot see, so the report
     carries no information either way. Do NOT map silence to negative.
   - "indeterminate" when the report names the finding but its wording genuinely does not settle the rubric's
     question (for example "meniscal tear" with no statement of surface contact, or "chondral damage" with no
     grade or extent). Do not guess: "indeterminate" is a real answer and it is used often.
   - "positive" or "negative" only when the wording does settle it under the criteria above.
4. Translate clinical vocabulary into the rubric's criteria where the mapping is standard and you are confident:
   Outerbridge or ICRS grade III-IV cartilage loss is greater than 50 percent thickness; grade I-II is not.
   A "grade 1" or "low-grade" sprain is not a high-grade tear. "Intrasubstance" signal does not reach the surface.
   "Bucket-handle", "displaced fragment", "truncated" are morphologic abnormalities. State the mapping you used in
   "why".
5. Severity words are load-bearing. Record them in "sev": none | minimal | mild | moderate | marked |
   unqualified. "unqualified" means the finding is asserted with no severity word at all ("joint effusion.").
   Read them in the report's own language (derrame leve, kleine Ergussbildung, hafif efuzyon, and so on).
6. "conf" is an integer 0-100: your probability that the CONSENSUS LABEL IS POSITIVE. Be calibrated, not
   decisive. A report-mild effusion is neither 5 nor 95. A silent finding takes the base rate you would expect for
   that finding in a knee MRI population, not 0. A definite full-thickness ACL tear is 90 or above.
7. "why" is at most 8 words naming what decided it (">50% fibres met", "mild only", "surface contact not stated",
   "ICRS III mapped to >50%"). Give it ONLY when "says" is not "silent"; leave it out for silent findings.

The reports are multilingual: Spanish, English, Turkish, Croatian, Greek, Bulgarian, German, Dutch, French. Read
each in its original language; do not translate before judging.
```

## Batch instructions

```text
YOUR INPUT is below: 60 radiology reports, each preceded by a line "=== idx K ===" giving its index.
Read every report. Nothing is to be looked up and no tool other than the structured output is needed.

YOUR OUTPUT. Return all 60 reports in "reports", one object per report: "idx" and "f", where "f" holds all twelve
findings (acl, mcl, medial_meniscus, lateral_meniscus, medial_oa, lateral_oa, pf_oa, effusion, synovitis, bakers,
contusion, fracture) for that report, even when the report is silent about a finding. Work through the reports in
order. Do not skip a report because it is short, and do not merge two reports.

<the 60 reports>
```

## Output schema

```text
{
  "reports": [
    {
      "idx": <integer>,
      "f": {
        "<finding>": {
          "says":   "asserts | denies | silent | uncertain",
          "sev":    "none | minimal | mild | moderate | marked | unqualified",
          "rubric": "positive | negative | indeterminate | no_evidence",
          "conf":   <integer 0-100>,
          "why":    "<optional, at most 8 words>"
        },
        ... one entry for each of the 12 findings
      }
    }
  ]
}
```
