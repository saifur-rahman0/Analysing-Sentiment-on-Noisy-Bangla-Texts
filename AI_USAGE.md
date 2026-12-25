# AI Usage

AI tools were used as a coding, writing, and verification assistant throughout this task. All experimental runs, final decisions, and submissions were handled by me.

| Part | What I did | What the AI did |
|---|---|---|
| `PREDICTIONS.md` | Formulated the core hypotheses and caveats in Bangla (same training data, 3 classes, 3 seeds), reviewed and edited the draft (added the temperature-scaling caveat), and committed it before any student training | Created the template, explained the concepts, suggested a ranking and falsification criteria, drafted the English text from my notes, and polished grammar |
| Notebook | Defined the scope and structure (widened data checks and placed them before modeling), reviewed the code, modified parts of it, split it into smaller cells, and removed unnecessary text | Proposed the cleaning pipeline and hyperparameters, and wrote the initial code for data auditing, cleaning, training, custom loss functions, and analysis |
| Running the experiments | Executed the full 16-run notebook top-to-bottom on a Kaggle GPU (Tesla T4), monitored the logs, collected outputs, and organized the repository commits | — |
| Testing & verification | Provided the outputs and `Test.csv` results for auditing, and reviewed the verification report | Smoke-tested the notebook on a small sample; independently recomputed all test metrics, probability sums, student means/stds, `chosen_T`, and disagreement counts from the saved CSV files |
| `.gitignore` | Reviewed, trimmed, and chose which files to exclude (datasets, zips, Kaggle metadata) | Drafted the initial `.gitignore` |
| `REPORT.md` | Directed the content, restructured and rewrote the report in clearer prose (including formatting and LaTeX math), checked the 10 Bangla error explanations, and made final editing decisions | Drafted the initial version from the saved results, cross-checked all numbers, tables, math formatting, and word counts against `results.json` and the prediction CSVs, and applied requested wording and spelling edits |
