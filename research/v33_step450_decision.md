# V33 checkpoint 450 decision

The V33 continuation selected 5,810 previously unused training articles,
including 4,895 V10 and 915 V2 articles. The planned pass has 12,000 encoded
examples and 3,000 optimizer steps. Training was paused after checkpoint 450
to test whether the extra training showed an early benefit.

On the first 30 frozen V26 validation articles, with identical oracle and
predicted locations for both adapters:

| Condition | V21 baseline | V33 step 450 |
| --- | ---: | ---: |
| Gold-location full exact | 15/30 | 15/30 |
| Predicted-location full exact | 9/30 | 9/30 |
| Gold-location mean edit-content F1 | 0.761 | 0.741 |
| Predicted-location mean edit-content F1 | 0.504 | 0.501 |

Four oracle outputs and eight predicted-location outputs changed, but none
crossed the exact-match boundary. Paired exact gains and losses are both zero.
The saved V31 candidate union remains 13/30 after adding V33's top-one output.

Decision: do not spend the remaining ~2,550 training steps or expand this
checkpoint to 100/300 as a performance claim. Checkpoint 450 is an early
screen, so it cannot prove that a fully trained V33 model would fail; it shows
no positive signal that warrants the present compute cost. Further generation
training should use a targeted error mechanism and a small paired pilot before
a full run. A separate manual review should measure supported semantic success
because silver full exact misses plausible surface variants and some silver
targets contain content absent from cited evidence.
