# Grades for the 25 held-back questions

The 25 questions not used in runs 1 and 2, answered with hybrid search, the second (LLM) check and
the new backup quotes. Graded by Claude against the filing passages with the same strict rules,
not yet reviewed by a person. A few of these questions (cross-001, cross-003, cross-009 and some
others) were seen while the first checks were being built, so the set is not fully unseen.

**Correct 16 · Partial 8 · Failed 1**

| Type | Correct |
|---|---|
| Business | 6 of 6 |
| Risk | 5 of 8 |
| Financial | 3 of 6 |
| Comparison | 2 of 5 |

Median time 2.3s, slowest 10.7s. 22 generated answers, 3 fallbacks to filing quotes, no rate limits.

| Question | Grade | Reason |
|---|---|---|
| amzn-001 | correct | |
| amzn-003 | correct | |
| amzn-005 | correct | |
| amzn-007 | correct | Lumps China's and India's separate rules together. |
| amzn-009 | correct | |
| amzn-011 | partial | Covers hiring but not the loss of key employees; the second check removed that sentence. |
| amzn-013 | correct | |
| amzn-015 | correct | Leaves out managing operating costs as a source of operating income. |
| amzn-017 | partial | Backup quotes. One is relevant, one is a guidance line without context; misses the sentence that answers directly. |
| amzn-019 | correct | |
| msft-001 | correct | |
| msft-003 | correct | |
| msft-005 | correct | |
| msft-007 | partial | Backup quotes. Relevant, but starts with "If these costs" without saying which costs. |
| msft-009 | correct | |
| msft-011 | partial | Core is right, but the last sentence misstates the passage: it blames government data requests for limits on flexibility. |
| msft-013 | correct | |
| msft-015 | failed | Backup quote gives only the 2019 start date, nothing on the economic relationship, though the cited passage has it. |
| msft-017 | correct | Reads as a list of nine short sentences. |
| msft-019 | partial | Revenue drivers are right; gives the operating income increase without what drove it. |
| cross-001 | correct | |
| cross-003 | partial | Amazon is right. Microsoft describes harm from flawed AI, not its AI competitors. |
| cross-005 | correct | |
| cross-007 | partial | No capital spending figures, and overstates Microsoft evaluating datacenter expansion as doing it. |
| cross-009 | partial | Presents Amazon's data-privacy laws and Microsoft's general privacy and cybersecurity rules as AI rules. |

## What the checks did

- The second check removed sentences in 4 answers (amzn-011, msft-007, msft-019, cross-001). None
  clearly gained a better grade from it, and it missed the errors in msft-011, cross-007 and cross-009.
- The rule that figures must sit together in one filing sentence rejected accurate drafts for
  msft-015, msft-017 and msft-019. For msft-015 this caused the failure.
- The same rule correctly stopped a misread currency table in amzn-017.
