# V18 diagnosis and V19 controlled pilot

## What the paired results say

The first 20 articles are a previously inspected silver development slice.
V17 and V18 have the same four exact end-to-end articles. V18's gold-location
oracle is also four exact, but returns KEEP in eight cases and loses 0.194
edit-content F1 relative to V17's oracle (0.502 versus 0.696). Its 2,956
positives were accompanied by 2,947 null-target negatives, compared with only
234 older-evidence negatives in V17. The inference is that V18 has learned
too much abstention for this forced-edit diagnostic; this is not evidence that
additional negative examples will improve generation.

The larger V17 paired 100-article run has V2 forced 20 exact, V17 predicted
23 exact, and V17 with gold location/citation 38 exact. Thus source-span and
evidence selection are substantial bottlenecks. In a retrospective local
coverage audit of the interleaved V2/V16 proposal lists, the first 4 contain
an exactly reconstructable span with a silver-cited reference in 53/100
articles and the first 8 in 66/100. This checks whether some replacement
string could reproduce the target; it is an *upper bound on reachability*,
not generated output, factual support, or achievable accuracy. Exact gold
offset matching gives stricter counts because other spans can produce the
same revised text. The V17 first-20 exhaustive run generated 73/80 valid
responses but reached only 5 exact with retrospective best-of-four selection;
mean token likelihood selection reached two. A better reranker alone cannot
solve candidate generation under these outputs.

V12 already trained a window infiller and obtained 14/100 exact after 500
optimizer steps; its candidate oracle was 18/100. V19 tests a narrower,
different hypothesis on the stronger V17 format: the training target should
match variable *reconstructable* candidate boundaries, rather than only one
stored gold window. V19 does not use a V18 hard-negative checkpoint.

## Literature rationale

FRUIT-WIKI contains more than 170,000 distantly supervised snapshot pairs,
but its silver citations and the filtered short-edit subset are smaller and
noisy [FRUIT](https://aclanthology.org/2022.naacl-main.269/). This project
currently has 36,507 distinct training edits from 32,123 articles in its
V10-derived pool, but V17/V18 selected 5,000 and encoded only 2,956 positive
examples. It is premature to blame the original corpus size alone. V10 used
far more training examples in a full-sentence T5 objective without beating V2
on the first 20 articles.

Span-local generation follows [Seq2Edits](https://aclanthology.org/2020.emnlp-main.418/)
and the preservation/insertion decomposition in
[FELIX](https://aclanthology.org/2020.findings-emnlp.111/) and
[EdiT5](https://aclanthology.org/2022.findings-emnlp.156/).
[Editing roll-in](https://aclanthology.org/2022.acl-long.520/) motivates
matching training inputs to the locations a model sees at inference. A
separate proposal scorer, trained on independent training proposals, is
supported by [edit reranking](https://aclanthology.org/2022.emnlp-main.785/),
but V17's low candidate exact oracle means it should follow generator and
candidate improvements. [Fact-based Text Editing](https://aclanthology.org/2020.acl-main.17/)
offers additional draft/fact/revision data; its table-to-text task differs
from FRUIT, so it is a later domain-transfer ablation after using native edits.

## V19 pilot and decision rule

The pilot keeps V17's Qwen3-8B, JSON replacement prompt, 5,000 selected
edits, one-pass QLoRA, and V2-first candidate order. For each supported
training edit it constructs one additional boundary variant. A variant is
accepted only when splicing its replacement into the old sentence exactly
reproduces the silver target, with both source and target spans at most 80
characters. Variants may widen either side of the stored edit or use a
minimal word-aligned boundary. The 234-style older-evidence negatives remain;
V18's abundant wrong-location null examples are omitted. On the first 100
development rows, 76 of 81 rows with usable cited targets admit a second
training variant. This is a data-shape check, not an evaluation result.

First evaluate the same 20 paired articles as V17. Check gold-location
accuracy, KEEP rate, first-valid predicted exact, and every per-row change.
Then evaluate the full 100 even if the 20-row exact count is tied, since this
small slice is unstable. An improvement in oracle generation without a
predicted improvement points to candidate selection; improvements in neither
mean no justification for scaling this V19 format. If V19 helps, train the
same architecture on more *distinct supported* V10 edits (for example 10k,
then 20k selected), with the ratio of positives to negatives and the sampling
protocol held fixed. The next structural step is a learned proposal scorer
trained on out-of-fold generated training candidates, followed by a frozen
test and a blinded human audit of semantic correctness and evidence support.
Do not tune a deployable scorer using development gold spans or exact labels.
