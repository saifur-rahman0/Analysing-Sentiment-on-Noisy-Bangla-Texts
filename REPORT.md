# Does Dark Knowledge Help a Small Bangla Sentiment Model?

## Short Answer

In this experiment, dark knowledge did not produce a measurable improvement.

All three students trained with guidance from the teacher achieved slightly higher average test scores than the student trained only on gold labels. The improvements ranged from 0.005 to 0.007 macro-F1. However, these differences were small relative to the variation between training runs, so there is not enough evidence to say that the gains were meaningful.

More specifically, telling the student which incorrect class the teacher considered more likely, the actual dark knowledge, did not help. The measured change (S4 to S3) was −0.0016 macro-F1.

The results below come from `results/results.json` and calculations based on the prediction files in `results/predictions/`.

## A. Checking the Data

### Why the Original Data Files Can Give a Misleading Result

A closer look at the dataset showed that many comments appear in more than one split. This means that some validation and test examples are not genuinely new to the model: similar or identical comments may already have appeared during training.

Checking for duplicates using the raw text alone is not enough. The same comment can look slightly different because of extra spaces, punctuation, or the use of Bangla versus English numerals. For example, `১০০` and `100` represent the same number.

To identify these repeated comments, I created a matching key from normalized text. The matching process ignores capitalization, punctuation and spacing, and converts digits to a common form. This key is used only to detect matching comments; the models themselves receive the normalized text.

The comparison revealed the following:

| Problem | Exact text | Match key |
|---|---:|---:|
| Training rows that repeat an earlier training row | 542 | 1,682 |
| Training rows whose repeated copies have conflicting labels | 225 | 318 |
| Validation rows that also appear in training | 145 | 443 (28%) |
| Test rows that also appear in training | 149 | 438 (28%) |
| Test rows that also appear in validation | 16 | 70 |

### How Much Does This Affect the Score?

The overlap has a noticeable effect on evaluation. A simple TF-IDF classifier trained on the original training file achieved a validation macro-F1 of 0.762 on comments that also appeared in training. On comments that did not appear in training, its score fell to 0.619.

The overall validation score was 0.659. Looking at that single number hides the difference between repeated and unseen comments.

### Cleaning the Splits

To reduce this problem, I kept the official test set unchanged and removed overlapping or problematic examples from the training and validation sets.

| Step | Train | Validation | Test |
|---|---:|---:|---:|
| Before cleaning | 12,575 | 1,567 | 1,586 |
| Remove rows that also appear in test | 12,127 | 1,497 | — |
| Remove rows that also appear in validation | 11,673 | — | — |
| Remove comments with conflicting labels | 11,367 | 1,495 | — |
| Keep only one copy of each comment | 9,880 | 1,478 | — |
| Remove near-duplicates of evaluation rows (cosine ≥ 0.8) | **9,868** | **1,477** | **1,586** |

The class proportions changed by no more than 2.3 percentage points after cleaning.

## C. Experimental Results

I selected the temperature value $T = 8$ using the validation set with S3 and seed 1. The validation macro-F1 scores for $T = 1, 2, 4,$ and $8$ were 0.6480, 0.6458, 0.6553, and 0.6574, respectively.

The test set was not used to make training decisions or choose hyperparameters. It was evaluated only after the training process and experimental choices were complete.

| Model | Validation macro-F1 | Test macro-F1 | Parameters | CPU latency, median (95th percentile) |
|---|---:|---:|---:|---:|
| Teacher (1 seed) | 0.6872 | 0.6755 | 110.6 M | 83 ms (125 ms) |
| S1: gold labels only | 0.6455 ± 0.0044 | 0.6421 ± 0.0091 | 13.7 M | 14 ms (21 ms) |
| S2: + teacher's top class | 0.6502 ± 0.0092 | 0.6495 ± 0.0010 | 13.7 M | 14 ms (21 ms) |
| S3: + full soft labels | 0.6564 ± 0.0033 | 0.6474 ± 0.0051 | 13.7 M | 14 ms (21 ms) |
| S4: soft labels, non-top probabilities averaged | 0.6495 ± 0.0061 | 0.6490 ± 0.0020 | 13.7 M | 14 ms (21 ms) |

For the student models, each result is reported as the mean ± sample standard deviation across three random seeds. Latency was measured for one comment on a single CPU thread, excluding tokenization. Since all four students use the same architecture, latency was measured on one student model.

The students have around eight times fewer parameters than the teacher and run roughly six times faster. Their test scores are about 0.03 macro-F1 lower than the teacher's.

Before running the experiment, I expected the student models to perform in this order:

**S3 > S4 > S2 > S1**

The actual test ranking was:

**S2 > S4 > S3 > S1**

Only the prediction that S1 would perform last was correct. The other expectation was that the differences would be small and mostly within the variation between seeds. That expectation was consistent with the results.

## D. Understanding the Results

### D1. The KL-Divergence Gradient and the Role of T²

Let $p = \text{softmax}(t/T)$ and $q = \text{softmax}(s/T)$, where $t$ represents the teacher logits, $s$ the student logits, and $T$ the temperature. The teacher distribution $p$ does not depend on the student, so only the second part of the KL divergence contributes to the gradient:

$$KL(p \parallel q) = \sum_j p_j(\log p_j - \log q_j), \qquad \log q_j = \frac{s_j}{T} - \log \sum_k \exp\left(\frac{s_k}{T}\right)$$

The derivative of $\log q_j$ with respect to student logit $s_i$ is $\frac{1}{T}(\delta_{ij} - q_i)$, where $\delta_{ij}$ equals 1 when $i = j$, and 0 otherwise. Substituting this, and using the fact that the $p_j$ sum to 1:

$$\frac{\partial KL}{\partial s_i} = -\sum_j p_j \frac{1}{T}(\delta_{ij} - q_i) = \frac{q_i - p_i}{T}$$

The notebook also checks this result against automatic differentiation.

**Why is the loss multiplied by T²?** The gradient contains one factor of $1/T$. The second factor appears because a higher temperature makes both distributions softer. For a large temperature, $q_i \approx \frac{1}{3}(1 + (s_i - \bar{s})/T)$, and $p_i$ has the same form, so $q_i - p_i$ also shrinks like $1/T$. Combining both effects gives

$$\frac{\partial KL}{\partial s_i} \approx \frac{(s_i - \bar{s}) - (t_i - \bar{t})}{3T^2}$$

Multiplying by $T^2$ compensates for this. Changing the temperature then mainly changes the information carried by the soft labels, not the strength of the KL term compared with the gold-label loss.

**What happens if T² is removed from S3 at T = 8?** The KL gradient would be 64 times smaller. The average gradient lengths per comment, including the 0.5 loss weights, were:

| Student | Gold term | KL term with T² | KL term without T² |
|---|---:|---:|---:|
| Before training | 0.4075 | 0.5076 | 0.0079 (2% of the gold term) |
| Trained S1 | 0.1247 | 0.1400 | 0.0022 (2% of the gold term) |

The loss would become almost identical to 0.5 · CE(gold). AdamW is largely insensitive to a constant scaling of the loss, so S3 would likely behave much like S1. I did not train this version.

### D2. What Did Each Distillation Step Contribute?

| Step | What is added | Test gap | Gap per seed (1, 2, 3) | Bootstrap 95% range |
|---|---|---:|---|---|
| S1 → S2 | Teacher's top class | +0.0074 | +0.0129, −0.0018, +0.0111 | −0.003 to +0.018 |
| S2 → S4 | Teacher's confidence | −0.0005 | +0.0028, −0.0030, −0.0012 | −0.008 to +0.007 |
| S4 → S3 | Which incorrect class is more likely | −0.0016 | −0.0070, +0.0057, −0.0035 | −0.011 to +0.008 |

None of these steps produced a clear improvement. Every bootstrap range includes zero, and the direction of the change varies across seeds.

- **S1 → S2** was the only step with a noticeable positive average difference. However, the teacher's top class disagrees with the gold label on only 9.7% of training comments (about 957 of 9,868), so it adds new information on few examples. If the gain is real, it may come from comments whose gold label is uncertain.
- **S2 → S4** did not produce a visible improvement. It is also not an isolated test of confidence, because temperature and the $T^2$ scaling are introduced at the same step.
- **S4 → S3** is the closest test of dark knowledge, and it did not improve the result. There are two possible reasons. First, at $T = 8$ the average soft label on train was 0.43 / 0.31 / 0.26, so S4's averaging changes each non-top probability by only about 0.02. Second, the teacher's runner-up is predictable from its top class: on the test set it is neutral for 96% of comments predicted positive and 90% of those predicted negative. The ranking mostly repeats what the top class already says.

### D3. The Teacher's Confidence on Training and Validation Data

| Teacher, T = 1 | Train | Validation |
|---|---:|---:|
| Average top-class probability | 0.880 | 0.850 |
| Accuracy | 0.903 | 0.724 |
| Top class differs from gold label | 9.7% | 27.6% |

The difference in confidence is small (0.03), but the difference in accuracy is large (0.18). The teacher was fine-tuned on the same comments it later labels, so some of its training predictions reproduce labels it has learned. On new comments it is almost as confident but correct much less often, so it is overconfident there.

**Effect on the soft labels.** On the training set they are sharper and mostly repeat the gold labels, so they add little to what S1 already receives. They also hide how uncertain the teacher would be about a comment it had not seen. A higher temperature does not solve this: at $T = 8$ the averages become 0.432 and 0.425, but flattening every label does not restore the missing uncertainty about particular comments.

**Proposed fix: out-of-fold soft labels.** Divide the training set into five folds, fine-tune five teachers on four folds each, and label each fold with the teacher that did not train on it. Each teacher would need about 2.5 minutes on the same GPU. If this works, confidence and disagreement on the training data should move close to the validation values (0.85 and 28%). The trade-off is that each teacher sees 20% less data and may make more genuine mistakes. I have not run this experiment.

### D4. Are the Differences Larger Than the Variation Between Seeds?

**No, not reliably.** The standard deviation across seeds ranges from 0.001 to 0.009. The largest average gap between two students is 0.0074 (S1 → S2), and that gap has a standard deviation of 0.0080 across the three seeds. Its 95% t-interval, −0.013 to +0.027, includes zero. The ranking of the students also changes with every seed.

S3 had the best student validation score (0.6564) but ranked third on test. The temperature was selected using S3, seed 1 and that same validation set, so its validation score may be optimistic.

These experiments do **not** establish:

- **That distillation does not help.** Three seeds and 1,586 test comments cannot distinguish a gain of 0.01 from no gain.
- **That S2 is the best or most stable student.** Three runs give only a rough estimate of variation.
- **That T = 8 is the best temperature.** It beat T = 4 by only 0.002 with one seed, and it was the highest value tested.
- **That dark knowledge is generally useless.** I used one teacher seed, one dataset, one student size and three classes.
- **That small score differences are real quality differences.** Some gold labels are doubtful (Part E).

## E. Ten Disagreements Between the Teacher and S3 (Seed 1)

The teacher and S3 disagree on 363 of the 1,586 test comments. When compared with the gold labels, the teacher is correct on 191 of these disagreements, S3 is correct on 123, and neither model is correct on 49.

The following ten examples were selected randomly using a fixed seed. The row number is the zero-based index in `Test.csv`, and the probability shown is the model's predicted probability for its chosen class.

The explanations below are based on manual interpretation of the comments. These judgments are subjective, and the suggested reasons for model errors have not been experimentally verified.

| Row | Comment | Gold | Teacher | S3 | Assessment and possible explanation |
|---:|---|---|---|---|---|
| 28 | ভাই আমার ইচ্ছা ছিল ফটোগ্রাফি করা | positive | positive 0.64 | neutral 0.58 | **The gold label is doubtful; S3 seems more reasonable.** The comment describes a past wish to do photography but does not clearly express a judgment. The teacher may be responding to the word "ইচ্ছা" (wish). |
| 74 | সিঙ্গারা এক টাকা হওয়া দরকার । কিন্তু আমাদের ঢাকাতে সবাই বড়লক্স তাই দোকানদার গুলা দাম বাড়ায় ৫ টাকা করছে , কিন্তু সেই আগের মতন এ সব টেস্ট | positive | positive 0.79 | negative 0.76 | **The gold label is doubtful; S3 seems more reasonable.** Most of the comment complains about the price. Only the unclear final part about the taste could be interpreted as praise. |
| 114 | আমি জখনি জাই পাঁচ ভাইতে নাখেলে কেমন জানি অপুরন্ম থেকেই যায় | positive | positive 0.69 | negative 0.55 | **The teacher appears correct.** This is praise expressed through negative wording ("if I don't eat" and "something feels incomplete"). The spelling mistakes make the comment harder to interpret, and S3 may be reacting to the negative words. |
| 294 | যে দাম , এতা কি গাড়ি না বিমান | negative | negative 0.75 | neutral 0.74 | **The teacher appears correct.** This is a sarcastic complaint about the price. S3 may be interpreting it as a straightforward question. |
| 451 | তারাশঙ্কর বন্দোপাধ্যায়েরও একটা উপন্যাস আছে সপ্তপদী । উত্তম থেকে সুচিত্রার ছবিটা ঐ উপন্যাসের উপর ভিত্তি করেই নির্মিত কিনা জানি না | neutral | neutral 0.86 | positive 0.50 | **The teacher appears correct.** The comment provides information without expressing a clear opinion. S3 is also relatively uncertain, with a neutral probability of 0.48. |
| 537 | যোগ্য পুলিশের কৃতিত্ব আর স্বপ্নের ভালোবাসা. | positive | positive 0.94 | neutral 0.76 | **The teacher appears correct.** Words such as "যোগ্য" (worthy), "কৃতিত্ব" (achievement), and "ভালোবাসা" (love) suggest praise. The sentence is a fragment without a verb, which may explain why S3 predicts neutral. |
| 856 | আপনি সত্যি কথায় লেখেছেন । তাই আনেকের সত্যি হজম হবেনা | neutral | positive 0.83 | neutral 0.60 | **S3 agrees with the gold label, but the comment is ambiguous.** It praises the writer while criticizing the people who may not accept the truth. The teacher's positive prediction is also understandable. |
| 1044 | নুরু ভাইকে হত্যা করে না দেয় আবার | negative | negative 0.56 | neutral 0.71 | **The teacher appears correct.** The comment expresses fear about possible violence. It contains no direct opinion word, and even the teacher is not highly confident. Its neutral probability is 0.41. |
| 1323 | রিয়্যাল ট্যালেন্ট খুজে পাওয়া গেছে | positive | positive 0.97 | neutral 0.55 | **The teacher appears correct.** This is a clear expression of praise. However, the key phrase uses English words written in Bangla script, which the smaller model may recognize less reliably. |
| 1366 | সারা বাংলার পুলশেরা যেন এমন হয় । না বুঝে না শুনে কাউকে যেন হয়রানি ও নিয্যতন না করে । তা হলে দেখবেন বাংলাদেশ একদিন সোনার বাংলায় পরিণত হবে | positive | negative 0.69 | neutral 0.47 | **Neither model is correct; the gold label appears right.** The comment praises good examples of policing and expresses hope that this behavior will become more common. The teacher may be reacting to words related to harassment and torture. S3 is relatively close to a positive prediction, with a probability of 0.43. |

### Overall Observations from the Examples

In this small sample, the teacher appears correct in six cases. S3 agrees with the gold label in one ambiguous case, neither model is correct in one case, and the gold label appears doubtful in two cases.

One recurring pattern is that S3 tends to fall back on the neutral class when sentiment is implied rather than stated directly. This seems particularly noticeable in comments involving sarcasm, misspellings, or indirect expressions of opinion.

However, these ten examples are not enough to estimate how frequently the gold labels are incorrect or to establish a general pattern of model behavior.