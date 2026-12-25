# Predictions

Written and committed before any student model was trained.

| Student | Trained on |
|---|---|
| S1 | Gold labels only |
| S2 | Gold labels + the teacher's top class |
| S3 | Gold labels + the teacher's softened probabilities |
| S4 | Same as S3, but the two non-top probabilities are replaced by their average |

## My ranking (best to worst, by test macro-F1)

1. S3
2. S4
3. S2
4. S1

*(I expect the gaps to be small overall, and **S3 and S4 to be very close**.)*

## Reasons

- **S1 vs S2** (does the teacher's top class add anything to gold labels?): Slightly, if at all. On noisy or mislabeled comments, the teacher's top-1 prediction can act as mild label denoising. However, because the teacher is fine-tuned on the same training split that the student sees, it will likely agree with the gold label on most training examples, leaving limited new signal for S2 beyond S1.
- **S2 vs S4** (does the teacher's confidence add anything?): Yes, this is where I expect the most reliable (though still modest) gain. Preserving the teacher's confidence on the top class acts like input-dependent label smoothing: on ambiguous, sarcastic, or mixed-tone comments, it keeps the student from becoming overconfident. One caveat is that if the teacher is heavily overconfident on seen training examples (e.g., top-class probability near 0.99), the confidence signal becomes weak unless temperature `T` softens it enough. S4 also adds temperature scaling, so this step does not isolate confidence perfectly.
- **S4 vs S3** (does knowing which wrong class is more likely add anything?): At most a very small gain. Sentiment has an ordinal-like structure (Negative ↔ Neutral ↔ Positive), so knowing which non-top class is closer *could* help (e.g., distinguishing Neutral nuance from Negative on a Positive comment). However, with only 3 classes (so only 2 non-top classes), the amount of dark knowledge available per example is inherently small, and teacher overconfidence on the training split can flatten it further. If S4 beats S2 while S3 ≈ S4, that would show the gain comes from teacher confidence rather than dark knowledge.

## How sure I am

- Do I expect the gaps to be larger than the variation across seeds? Mostly no (or barely). With small expected gains, only 3 classes, teacher logits generated on the same training data, and only 3 seeds per student, I expect several pairwise differences—especially S3 vs S4 and S1 vs S2—to be close to or smaller than the seed-to-seed standard deviation. The S2 vs S4 step is the one most likely to exceed seed noise if temperature scaling effectively softens the teacher's probabilities.
- What result would prove me wrong?
  - **S3 beats S4 clearly beyond seed variation:** Dark knowledge (relative ranking of the two wrong classes) carries stronger signal than expected even with 3 classes.
  - **S4 clearly beats S3 across seeds:** The teacher's ranking between the two non-top classes adds noise rather than useful similarity structure.
  - **S2 matches or beats S4:** Confidence/softening does not drive the gain; hard pseudo-label denoising alone explains it.
  - **S1 matches or beats S2, S3, and S4:** Distillation does not help here (e.g., due to teacher overconfidence on train, or teacher errors propagating to the student).
