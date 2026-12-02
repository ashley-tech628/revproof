# V40 train-30 candidate review

Archive: `v40_pilot30_review.tgz`, SHA-256
`1558f09e9dd153346323b4ebf26a74f56b0e55687a5c6048d404b157fde4032b`.
The archived V40 code and local source agree by hash. This is an inspection of
train articles and silver labels, not a held-out or factual-support score.

## Result and failure modes

Thirty articles produced 30 real Qwen baseline candidates and 15 distinct
prose-plan candidates. Baseline silver full exact was 15/30, union exact was
also 15/30, and the table branch contributed zero. Among the 15 distinct
prose candidates, 8 would replace an already exact baseline with a nonexact
sentence. Seven prose candidates leaked literal `<edit>` tags into the output.
Deleting only those tags posthoc gives three exact prose outputs, **all three
on articles already exact for Qwen**. Format cleanup cannot create an
incremental silver hit in this cohort.

| ID | Observation |
| --- | --- |
| 18555540 | Rewrites `tri-cable` to a `3S lift` phrase with literal markup and `gondola lift` duplication; baseline matches silver. |
| 14680531 | Drops the player's `center` position, although table `Position: C` supports it; baseline matches silver. |
| 3130579 | Removes baseline's duplicate league phrase but also loses `professional` and `in Taiwan`; cited player biography does not independently establish the whole team description. |
| 51959678 | Both replace NXT with Raw. Prose avoids baseline's extra `main roster` claim, but leaks markup and is not a clean complete edit; potential support improvement needs human review. |
| 59792795 | Copies page-title underscore into club name (`Elverum_Håndball`); baseline uses natural spelling and matches silver. |
| 60198568 | Chooses `BHM` from another player's table entry; the evidence pairs `Ward` with `NCA`. Baseline correctly uses North Carolina FC and matches silver. |
| 25076719 | Removes only a space before the final period; baseline matches silver. |
| 49128034, 11487544, 58586697 | Emit baseline-equivalent facts with literal markup; cleaning tags only reproduces an already exact baseline. |
| 53472532 | Drops `on loan from FC Utrecht` although the cited transfer row explicitly says `On loan`. |
| 59663317 | Drops defensive-midfielder role and does not add the loan relationship shown by `Loan out`; baseline also misses the loan but preserves the role. |
| 47645117 | Drops the Liga ACB qualifier when only the team needed changing. |
| 59118092 | Emits marked-up `Tijuana`; cleaning tags reproduces the baseline and still misses silver's `Club Tijuana` wording. |
| 13474204 | Rewrites the town description using evidence about a church, while the silver target edits another sentence. Neither branch has a supported target sentence. |

The `old_relation` schema is often misunderstood by the base Qwen model: it
labels a synonym or unrelated old fact as obsolete. Literal occurrence of a
new value anywhere in an evidence item is also too weak for a multi-row table.
The generic prose branch does not add a credible complete factual update in
these 30 cases. The only possible partial support benefit is row 51959678 and
it needs a clean candidate and human verification.

## Decision

Do not expand this V40 branch to 200 rows and do not train its comparator.
The 15 distinct alternatives offer no new silver exact, while the missing
loan, role and league facts and wrong-row `BHM` show real selection risk.
Keep the trained Qwen baseline. For a next experiment, choose a narrow error
class with an explicit subject–relation–value evidence path and a deterministic
preservation check; first show complementary candidates before fitting any
selector. The untouched 682 remain reserved.

Safety correction in local V40 source: `parse_prose` now rejects literal
`<edit>` tags as `markup_leaked`. It is not in the already uploaded DataHub
archive, and no rerun of that archive is recommended.
