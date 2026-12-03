# Mirage round forecasts · English speaker script

Open the PowerPoint and the offline replay in separate windows. Reset the replay to 115 seconds before class. Use the static fallback PDF with one page per reveal if the browser is unavailable. Keep the results appendix open for questions.

## Slide 1 — At 115 seconds, what happens next?

**Cue · 0:00–1:22.** Switch to the offline replay after the opening sentence. Leave it at 115 seconds for a show of hands. Allow 8 seconds for votes. Advance once to 120 seconds. Allow 3 seconds for an answer to the bomb question, then advance through 125 seconds to the result. Return to the slides.

**Say**

We are watching FaZe play The MongolZ on Mirage. It is round nine, one hundred and fifteen seconds after freeze time. FaZe is defending as CT. One player on each side is alive, and the bomb is already planted. All three models favor the attacking side here, but they give FaZe very different chances.

Raise your hand if you think the estimated CT chance will rise at the next snapshot. Fall? Stay close?

Let’s step forward five seconds. The last T is gone, and now all three forecasts are close to ninety percent. What still has to happen?

The bomb is still active. Here is our last prediction at one hundred and twenty-five seconds. The replay ends at the defuse. FaZe wins as CT.

## Slide 2 — Five seconds later, all three forecasts rise

**Cue · 1:22–2:27.** Point to 115 and 120 on the same time axis, then trace the two later event markers. Leave 3 seconds for the slide to settle.

**Say**

At one hundred and fifteen seconds, logistic regression gave FaZe forty-three point three percent. The pooled player model gave thirty-six point six, and the Transformer gave twenty-seven point four. Five seconds later those forecasts are eighty-seven point five, eighty-nine point four, and eighty-eight point two.

The recording places the last T’s death at one hundred and nineteen point five three seconds. The next snapshot still has a planted bomb. The defuse ends the round at one hundred and twenty-six point five six seconds. Our lines stop at the last forecast. Movement, health, and time can also change between ticks. This replay shows how the probabilities update. The comparison across matches tells us how well they forecast.

## Slide 3 — What do player details add?

**Cue · 2:27–3:30.** Read the three left-hand labels in order. Point to the Fig. 4 citation after explaining the prediction target.

**Say**

Our target is the chance that CT will win the current round, given information available at this instant. A sequence of these estimates can help a viewer follow the round or help an analyst find a moment to review.

An early example is Figure Four in Xenopoulos, Doraiswamy, and Silva. They modeled professional Counter-Strike: Global Offensive with game states sampled at footsteps, damage, and bomb events. Section Four C describes the probability model and Table Two reports log loss, Brier score, and AUC under their protocol.

We use five-second CS2 Mirage snapshots. We ask whether three distance summaries help, whether individual coordinates add information beyond existing team summaries, and whether attention helps when both player models receive the same inputs.

## Slide 4 — Match the inputs. Keep time moving forward.

**Cue · 3:30–4:51.** Point first to the shared inputs, then to the chronology. Pause for 4 seconds while the audience reads the counts.

**Say**

We align snapshots by match, map, replay hash, round, and tick. Every frozen V1 tick in the historical experiment had its expected roster states. Recomputing counts and team health from those players reproduced the team features.

Both player models use the same forty-seven V1 features plus side, position, health, armor, and weapon categories for each living player. One averages and takes maxima within each team. The other uses attention with a round token and masks padding. Their parameter counts differ by fifty-four. Shuffling the player tokens changed probabilities only within floating-point error.

We evaluate four chronological outer folds covering thirty-four matches. The central fold fits on forty-seven and holds out ten. Earlier results choose each checkpoint. Preprocessing uses fit data. We average three seeds. The fifty previously observed matches are a separate retrospective check with locked fits.

## Slide 5 — Attention trailed matched pooling

**Cue · 4:51–6:13.** Point to zero for 4 seconds. Work down the three rows. Put the dot and square in their evaluation scopes before quoting intervals.

**Say**

Each mark is the candidate’s log loss minus the reference model’s. To the left of zero, the candidate assigns better probabilities on average. Each interval resamples the same whole matches for both models.

The distance summaries reduce outer log loss by about four ten-thousandths. The retrospective point estimate goes the other way. With individual XYZ, the outer gain is about six ten-thousandths and the interval crosses zero. The retrospective gain is about two thousandths. Both coordinate arms still use V1 location summaries.

Attention comes out about five thousandths worse than matched pooling on the outer matches, and that selected-step interval just crosses zero. The retrospective interval favors pooling. At the same five hundred and twelve steps, attention is about two hundredths worse on the outer matches, with the whole interval above zero. This is the comparison that isolates our architecture choice most directly.

## Slide 6 — Later training widened the loss gap

**Cue · 6:13–7:10.** Follow the two lines with the cursor. Pause on the earlier checkpoint annotation before describing how it was chosen.

**Say**

The training curves help explain why the checkpoint matters. This is the player Transformer in the Bounty and Esports World Cup fold. From step two hundred and eighty-eight to step fifteen hundred and thirty-six, the fit loss falls from about point four two to point three one. On the outer matches, the loss rises from point four three to about point five zero.

That divergence is evidence of overfitting. The vertical line is at the checkpoint chosen from the earlier Cologne fold. We inspected the Bounty and EWC curve to diagnose training. Earlier selection narrowed the attention gap, and the attention model still had a worse point estimate than pooling.

## Slide 7 — The V1 small MLP scored lowest

**Cue · 7:10–8:01.** Point to the two columns, then the paired interval. Take a breath before the provisional model choice.

**Say**

Across the matched models, the small V1 multilayer perceptron has the lowest log loss point estimate in each scope. On the thirty-four outer matches the scores are about point four four four for that MLP and point four four six for logistic regression.

Their paired interval includes zero. We would carry forward the small MLP as the leading candidate and logistic regression as the reference. The best player-level candidate selected on prior data was pooling. It and the Transformer both scored above the small MLP in these aggregate comparisons. The appendix has Brier, AUC, and the event and seed breakdowns.

## Slide 8 — Start with a fresh event

**Cue · 8:01–9:04.** Pause briefly after “freeze.” Point to the reservation line. Invite questions after the last sentence.

**Say**

Our next test would freeze the models and use a fresh event to measure both log loss and calibration. Bucharest stays held out. Every stage of the Singapore Major is reserved for the earlier forty-nine-match frozen study.

There is a spatial hypothesis worth testing. Two players can be close in straight-line distance with a wall between them. Xenopoulos and colleagues measured shortest paths on a navigation mesh. We would test comparable route-based summaries on Mirage, using the same prediction targets and splits for both kinds of distance features.

The replay showed what the models did during a real round. The grouped match scores tell us which models we should take into the next evaluation. We’re happy to take questions.

## Rehearsal prompts

- Aim to complete the replay and slide 2 by 2:27. If discussion runs long, spend one sentence on the prior paper and keep the three paired comparisons.
- Advance to 120 s after the vote. Advance to 125 s, then use **Show round result**. In the static replay PDF, start on page 1 and advance one page at a time.
- For the paired chart, say left means lower loss, then name both scopes. Explain that 50 previously inspected matches were reused for a locked check.
- Speak the signs from the model named first. For “Transformer minus pooling,” a positive difference favors pooling.
- Keep about 55 seconds in reserve within the 10-minute cap. If the class asks a question mid-demo, answer it after the vote and transition directly to the matched comparison.

## Three questions to rehearse

**Why log loss?** It evaluates the probability assigned to the actual winner. If CT wins, predicting 0.90 costs about 0.105, while predicting 0.10 costs about 2.303. We average within a round before averaging rounds, so a long round does not receive more weight just because it has more snapshots. Brier measures squared error and AUC measures ranking.

**Why resample matches?** Adjacent snapshots and rounds from the same match share context. Each bootstrap draw samples whole matches and uses the same sampled matches and counts for both models. Each model’s round-equal score is recomputed, followed by a paired difference. The 95% percentile interval summarizes sampling variation for this set of matches. New-event shifts require new data.

**What would convince you that the result generalizes?** A protocol frozen before opening an independent event, the same five-second target grid, the same candidates and selection rule, and paired scores with calibration diagnostics. I would look for an improvement large enough to matter, with similar directions across tournaments and seeds. The 50 already observed matches are a locked retrospective check, and Bucharest remains available as a held-out event.

## Related work

P. Xenopoulos, H. Doraiswamy, and C. Silva, “Valuing Player Actions in Counter-Strike: Global Offensive,” 2020. Fig. 4 illustrates in-round changes. Section IV-C and Table II describe their probability estimation and evaluation. Section III-D gives the navigation-mesh distance. [arXiv:2011.01324v2](https://arxiv.org/html/2011.01324v2)
