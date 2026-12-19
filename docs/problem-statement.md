# Problem statement

**HCLTech "Future Ready AI Engineer" Hackathon 2026: Intelligent IT Ticket Analysis and Resolution Assistant**

Build an assistant that helps an IT support analyst handle a new ticket faster and more reliably. It should
classify the ticket, find similar past tickets, and recommend a resolution that is based only on how past
tickets were actually resolved, with the evidence shown.

## Functional requirements

| ID | Requirement |
|---|---|
| FR-01 Classification | Category, subcategory, type and priority from a defined taxonomy, each with a confidence score. |
| FR-02 Similarity | Retrieve and rank similar past tickets; flag near-duplicates. |
| FR-03 Resolution | Recommend one or more resolution paths based only on past resolutions in the dataset or an approved knowledge base. |
| FR-04 Evidence | For every recommendation, show the source ticket ID, the relevant excerpt and why it supports the fix. |
| FR-05 Confidence and fallback | Weak or conflicting evidence leads to low confidence, a clarification question or escalation, never a confident guess. |
| FR-06 Feedback | The analyst marks each recommendation or match as useful, incorrect or unresolved. |
| FR-07 Filters | Filter search by the fields the data has (category, subcategory, type, priority). |
| FR-08 Audit | Store the input, prediction, retrieved evidence, recommendation and analyst decision for every analysis. |
| FR-09 MTTR | Record created, recommendation, decision and resolved times; report handling time with the assistant against a manual baseline. |

**Out of scope:** closing tickets automatically, running fixes, connecting to real ServiceNow or Jira.

## Our understanding

- **Who is the user?** An IT service desk analyst who receives a steady stream of tickets, many of them
  variations of problems the team has already solved.
- **What problem do they have?** Sorting tickets and finding how a similar issue was fixed before takes time
  and depends on what each analyst remembers. A generic AI answer is risky because it can sound confident
  while being wrong.
- **What does success look like?** Correct classification, relevant past tickets, and fix steps that each
  point to a real past ticket. When the evidence is weak, the assistant says so and asks or escalates instead
  of guessing. Our guiding principle: *every recommendation shows its proof, and when the proof is weak, the
  system says so.*

## Facts about the data that shaped our design

- 23,742 English tickets with title, description, tags, category (10), subcategory (128, long tail),
  type (4) and priority (3), plus the agent's reply.
- **Label leakage:** the subcategory equals the first tag in 99.9% of rows, so tags are never used as model
  input. The model only sees title + description.
- Many tickets are reworded copies of each other, so we split by "family" to keep copies out of the test set.
- There are no timestamps, so MTTR has to come from times logged by our app, not from the dataset.
