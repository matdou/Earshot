# Earshot: proposal brief (Stage 1a)

Due November 21, 6 pm. Team: Mathis Doutre, Jules Charrier, Pauline Arrighi.

The brief describes the question and our objectives. It does not describe work done.

## The brief (to submit)

**Earshot: finding where and when a recording was made from the aircraft heard in it**

Small propeller planes and helicopters are heard almost everywhere, and their engine tone drops as they pass, which tells how fast and how close they were. At the same time, nearly every aircraft broadcasts its position, and those broadcasts are archived publicly, second by second. Put together, a place and a time predict which aircraft should be heard in a recording, and when. Our project asks whether that is enough to check a claim about where and when an audio or video recording was made, or to find the place when no claim is given. The question matters because it ends in decisions: accept or reject a claim, knowing that wrongly confirming a false one is much worse than saying "we can't tell"; decide how long to record at a place to have a good chance of hearing enough aircraft; and know in advance which places and hours carry too little traffic to be useful.

We plan to use several methods from class. Count models (Poisson, negative binomial, latent classes) describe how often aircraft pass near a point, and timing models with censoring (exponential, Weibull, gamma mixtures) describe how long one waits for the first close pass. Logistic regression estimates the chance that a passing aircraft is actually heard, given its distance, altitude and type, with cross-validation to choose between models. Simulation, using synthetic recordings built from real flight tracks and permutation tests over wrong times and places, measures how often the method would confirm a false claim. An A/B test on held-out sites compares competing models. From these estimates we will derive simple rules: a confirmation threshold that keeps false confirmations under a chosen rate, and a recording length that reaches a target chance of success.

**Data.**
- **Recordings:** Eclipse Soundscapes, a NASA-supported citizen-science project in which volunteers recorded outdoor audio at more than 100 US sites on April 8, 2024, with reported locations and start times. https://zenodo.org/communities/eclipsesoundscapes
- **Flight positions:** the adsb.lol archive, a free daily record of aircraft positions worldwide. https://github.com/adsblol/globe_history_2024
- **Synthetic recordings** rendered from real flight tracks, where the answer is known exactly.

## How the brief answers the course requirements

| Requirement | Where the brief answers it |
|---|---|
| A decision-making problem | Accept or reject a place-and-time claim; how long to record; which places and hours are worth using. |
| Regression, learning, simulation, optimization | Count and timing models; logistic regression with cross-validation; simulation and permutation tests; an A/B test; thresholds and recording lengths chosen to meet a target. |
| Personally relevant | Open-source verification and fact-checking: providing investigative journalists with an objective acoustic tool to verify or debunk where and when outdoor recordings were made when visual landmarks and metadata are missing. |
| Gather or simulate data | Two public datasets plus simulated recordings with known answers. |
| Proof of concept | Show the idea works on real recordings and measure its error rates; not a finished product. |

## Slide plan (final presentation)

1. **The idea.** A plane passes, its tone drops; the same plane appears in the public flight archive. Can that date and place a recording? *Interesting question.*
2. **The decisions.** Accept or reject a claim; how long to record; where it works. What a wrong answer costs. *Decision-making problem.*
3. **The data.** Volunteer recordings across the US and the flight archive. Map of sites, one day of low-altitude traffic. What is known exactly and what is only reported. *Data.*
4. **How often aircraft pass.** Count models compared; observed against fitted counts. *Regression (counts).*
5. **How long you wait.** Timing models; chance of at least one close pass after T minutes. *Regression (timing).*
6. **When a plane is heard.** Logistic regression on distance and altitude, models chosen by cross-validation over held-out sites. *Learning.*
7. **Scoring a place and time.** Predicted aircraft against heard aircraft, combined into one score; a map of the score around the true place. *Method, explained simply.*
8. **How often it would be wrong.** Simulation and permutation tests: false confirmations against misses. *Simulation.*
9. **Comparing models.** A/B test of two detection models on held-out sites. *A/B testing.*
10. **The rules.** Confirmation threshold against false-claim rate; recording length against chance of success; where and when it works. *Insights for decisions.*
11. **Limits.** Few sites, locations and clocks reported by volunteers, one region. *Proof of concept, honestly scoped.*
12. **Takeaways and next steps.**

Backup slides: model tables; comparison with other public tools that try the same idea.
