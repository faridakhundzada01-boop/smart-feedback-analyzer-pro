# Ten observed development errors

These are actual Model A outputs from [predictions.csv](predictions.csv), checked against the 48 labeled development reviews. A raw prediction is the returned label before applying the confidence cutoff. An aspect marked “absent” was omitted by the model. The explanations describe likely causes inferred from the text and the model's rules. Development examples were available for tuning.

| Review | Gold → observed | Likely cause |
|---|---|---|
| `dev-003` · az · “Bağlamanı söz verdikləri saatda təhvil aldım” | Overall positive → neutral. Delivery positive → neutral. | The review praises punctuality indirectly. The delivery rule recognizes handoff language but misses the reference to keeping a promise. |
| `dev-009` · az · “Kassada məbləğ əsassız yerə ikiqat oldu” | Overall negative → positive. Price negative → negative. | The price rule catches the negative cue “əsassız.” The independent overall classifier can disagree because it only uses character patterns learned from training reviews. |
| `dev-012` · az · “Operator sözümü kəsib telefonu bağladı” | Overall negative → raw positive, flagged low confidence. Service negative → neutral. | Cutting someone off and hanging up expresses dissatisfaction through actions. The rule recognizes “operator” but lacks those behavioral cues. |
| `dev-015` · az · “Qapaq yaxşı oturur, amma sap boşalır” | Overall mixed → mixed. Quality mixed → positive. | The complaint occurs in a second clause. The rule recognizes the lid as a quality cue and misses “sap,” so it drops the second quality mention. |
| `dev-025` · en · “They doubled the amount at checkout without a reason” | Overall negative → mixed. Price negative → neutral. | “Doubled” combined with “without a reason” conveys an unfair charge. The simple price rule recognizes the checkout amount without interpreting the change. |
| `dev-027` · en · “Wonderful delivery, only twenty days behind schedule!” | Overall negative → raw negative, flagged low confidence. Delivery negative → negative. | The sarcasm rule catches the complaint. Confidence still comes from the classifier's probability for negative, so the decision is withheld. |
| `dev-029` · en · “The total was reasonable, although the lining is fraying” | Overall mixed → neutral. Price positive → absent. Quality negative → negative. | “Total” alone is outside the price keyword list. Without the price mention, the aspect rule cannot signal conflicting tones. |
| `dev-034` · ru · “Крышка плотно садится, покрытие приятное” | Overall positive → mixed. Quality positive → neutral. | Splitting the sentence at the comma separates the pleasant finish from the recognized lid cue. “Плотно садится” is also missing from the positive cue list. |
| `dev-041` · ru · “На кассе без причины удвоили сумму” | Overall negative → positive. Price negative → neutral. | The rule identifies the price mention but misses the implication of an unexplained increase. The classifier also lacks closely related negative training examples. |
| `dev-048` · ru · “Сотрудник помог, хотя отправление шло целую неделю” | Overall mixed → raw positive, flagged low confidence. Service positive → positive. Delivery negative → neutral. | The rule catches the explicit praise and reads “a whole week” as a delivery fact. The wording signals the author's frustration with the wait. |

## Review the final test run

After manual labeling and provider setup, calibrate on development data and follow the [final-run instructions](../README.md#final-run-and-submission). Verify the new report says `split: test` and contains both models. Group [predictions.csv](predictions.csv) by review ID. Inspect wrong overall labels, missed or mislabeled aspects, and abstentions. Select ten observed cases across the languages and both models where available. Record the exact review, gold labels, model outputs and evidence, and a plausible cause for each. Report quota and other provider failures separately, since no sentiment was returned. Keep the frozen test set out of subsequent tuning.

The current ten examples are development errors. The manual holdout and live provider comparison are pending.
