# Data card

State this in the evaluation report.

## Sources

| Source | Rows | Real or synthetic | Use |
| --- | --- | --- | --- |
| Tobi-Bueck/customer-support-tickets (Kaggle: multilingual-customer-support-tickets), licence CC BY-NC 4.0 | English rows of the IT queues after cleaning | The Kaggle page tags it as synthetic; the Hugging Face card calls it "Labeled Customer Emails and Support Responses" | classifier training and test, history pool, evidence |
| `offline/demo_data.py` (`source = synthetic-demo`) | 600 | synthetic, template-generated | offline demo and tests only; never report its scores |
| `data/kb_articles.json` | 15-30 | write them yourselves or with an LLM; label LLM-written ones synthetic | approved knowledge evidence |

## Labels

- **category** = dataset `queue`; **subcategory** = dataset `tag_1`, with classes under 30 training tickets merged into "Other"; **priority** = dataset `priority` mapped to Low / Medium / High (critical → High, very low → Low); **type** = dataset `type`.
- None of these come from our own keyword rules, so the classifier does not just re-learn our rules.
- Human labels: `data/gold_set.csv` (80 test tickets + 10 vague ones, labelled by the team) and `eval/retrieval_judgments.csv` (30 queries × top 5).

## Synthetic columns (added by `offline/prepare_data.py`)

| Column | How it is made | Used for |
| --- | --- | --- |
| ticket_id | sequential | references |
| application | detected from the ticket text by keywords ("Other" if none) | filters and duplicate check only, never a classifier feature |
| environment | random prod / uat / dev (60 / 25 / 15 %) | filter only |
| assignment_group | queue + L1/L2 by priority | filter, suggested escalation group |
| status | train = Resolved, val/test = Closed, injected duplicates = Open | search, evidence, duplicates |
| restricted | 1 if the dataset tags include security, breach, compliance, malware or phishing | role rules |
| created_at | random over 2026 | search filters, duplicate window |
| resolved_at_manual | created_at + simulated hours by priority (High 4, Medium 9, Low 16, lognormal spread) | simulated MTTR baseline only |
| open duplicates | about 2 % of history tickets copied as Open, created in the last 20 h, with `source` naming the original | duplicate detection test |
| is_fix | answer is at least 200 characters, has at most 1 question mark and contains an action verb | which answers count as evidence |

## Splits

70 / 15 / 15 stratified by category, natural class mix, no resampling. Train = history pool and classifier
training; val = thresholds only; test = final evaluation, used once.
