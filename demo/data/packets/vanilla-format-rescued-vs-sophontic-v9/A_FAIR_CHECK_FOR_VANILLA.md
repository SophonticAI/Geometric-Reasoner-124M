# How the answer format affected Vanilla GPT-2

In open generation, the parser could not read 609 of Vanilla GPT-2’s 6,000 answers as True or False. To measure the effect of the answer format, the second run used the same model and puzzles and selected whichever of True or False the model scored higher.

| Measure | Open generation | True/False choice |
| --- | ---: | ---: |
| Unreadable answers | 609 / 6,000 | 0 / 6,000 |
| Individual answers correct | 45.45% | 50.42% |
| Pairs with both answers correct | 31 / 3,000 | 31 / 3,000 |

The format change improved individual-answer accuracy by 4.97 percentage points. The strict-flip count stayed at 31. Both sets of measurements are in the [baseline manifest](preview-manifest.json).
