# Linked Mazes v1 suites

Use **smoke** to check an installation, **dev** to tune a policy and **test** to evaluate a frozen policy. Each seed produces two episodes. Swapping one opening on the right board reverses the optimal first move on the left. Reset the policy between episodes and group results by seed to score both variants together.

| Suite | Pairs | Episodes | Reversal families | Pairs requiring 20 / 22 / 24 moves |
|---|---:|---:|---|---:|
| Smoke | 1 | 2 | 3-6 | 1 / 0 / 0 |
| Dev | 10 | 20 | 2-5, 3-6 | 4 / 4 / 2 |
| Test | 30 | 60 | 2-6, 3-5, 4-6 | 12 / 12 / 6 |

Smoke is seed 0 from dev. Count it once when aggregating results.

## What the split measures

Every shortest discrete route has one westward step. A family records the two possible columns immediately before that step, counting from zero. For family `3-6`, one variant reverses at column 3 and the other at column 6. Variants can occur in either order.

Dev and test share no reversal combinations. Test includes column 4, which never serves as a reversal in dev. Each family contributes the same number of pairs within its split. The two splits have matching proportions of shortest route lengths. Within each split, the optimal first left-pin action is equally often up and down for variant A, and likewise for B.

The split is public. It tests transfer to different combinations within one mechanism. The earlier pilot on seeds 0–19 covered all five families. The test suite excludes those seeds. Disclose any tuning on pilot cases or test families when reporting generalization.

## Reproducing an evaluation

The [seed manifest](../tasks/linked_mazes/suites.py) fixes both variants of every pair. A case ID such as `lm-0000-A` stays the same across suites. Episodes are sorted by the SHA-256 digest of `suites-v1:` followed by the case ID. Partner episodes are separated in dev and test. Keep IDs, seeds, family labels and layouts on the evaluator side.

```python
from linked_mazes.suites import cases

episodes = cases("dev")
custom = cases("custom", seeds=(7, 11, 42))
```

Explicit seeds replace the named suite. Supply one or more distinct nonnegative integers. The CLI accepts `--seeds 7 11 42`. Report these as custom results. The [suite tests](../tests/test_suites.py) verify geometry and order fingerprints, pair membership, lengths, first moves and split separation.
