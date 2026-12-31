# Labeling reviews

Use the original wording. Choose the language in which most of the meaning is expressed. The test set covers Azerbaijani, English, and Russian. Set aside reviews whose language or meaning you cannot reasonably resolve.

| Label | Use it when |
|---|---|
| positive | The review expresses praise or satisfaction. |
| negative | The review expresses criticism or dissatisfaction. |
| neutral | The review records a fact or mentions something without a clear judgment. |
| mixed | The text includes both genuine praise and genuine criticism. |

Label the overall review and each mentioned aspect independently. Use price for prices, discounts, and checkout charges. Use quality for an item's materials, condition, or performance. Use delivery for shipping, couriers, and collection. Use service for help, returns support, and interactions with staff. Leave the aspect cell empty when the text does not mention it. A factual reference can be neutral. An overall opinion can exist without any of the four aspects.

| Example for practice | Overall | Aspect labels |
|---|---|---|
| “Ehtiyat hissəsi ucuzdur, ancaq poçt bağlamanı səhv ünvana aparıb.” | mixed | price positive, delivery negative |
| “The camera has a sharp lens and a flimsy battery door.” | mixed | quality mixed |
| “Самовывоз назначен на пятницу.” | neutral | delivery neutral |
| “Brilliant. They sent it to my old address again.” | negative | delivery negative |
| “Продавец не был грубым.” | positive | service positive |

Use the context to interpret negation and sarcasm. A sarcastic compliment followed by a clearly negative event generally expresses one negative opinion. For mixed feedback, both opinions should be genuine. When displaying evidence, copy a short exact excerpt in the review's language, including words such as “не” or “not” when they change the meaning. For a mixed aspect, quote both opinions in one span when they fit. The required CSV stores the gold labels, and model outputs store the evidence.

## Fill and freeze the test set

1. Select 72 independent reviews. The template allocates 24 slots per language and six target slots per language and sentiment. Treat `target_overall` as a sampling aid. Set `overall` yourself after reading the review.
2. Fill `text`, `lang`, `overall`, and the applicable aspect cells. Keep the existing IDs. Use text you can publish and remove identifying details before labeling. Include both short and detailed reviews and a range of aspects in each language.
3. Have a second reader check ambiguous reviews or do a blind second pass. Settle disagreements before inspecting predictions. Record final class counts and how you chose the reviews.
4. Check for repeated reviews, paraphrases, translations, and reused template families across test and development material. The script's demo reviews and all examples in this guide stay outside the test set.
5. Freeze the test CSV before evaluation. Tune rules, prompts, and confidence thresholds on development data. Retain model mistakes on the final test and explain them in the report.
