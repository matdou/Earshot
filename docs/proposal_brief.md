# Earshot: proposal brief (Stage 1a)

Due November 21, 6 pm. Team: [names, 2–4 members].

The brief describes the question and our objectives. It does not describe work done.

## The brief (to submit)

**Earshot: can the aircraft heard in a recording tell us where and when it was made?**

A verification desk at a newsroom receives a video said to be filmed in a given town on a given afternoon. It has to decide whether to run it, and it usually has nothing to rely on but the claim itself. Our question is whether the sound of passing aircraft can settle that decision. Small propeller planes and helicopters fly low, they are heard for a minute or two, and their engine tone drops as they pass, which encodes how fast and how close they were. Every equipped aircraft also broadcasts its position, and those broadcasts are archived publicly, second by second. So a recording's claimed place and time make a prediction: these aircraft should have been heard, at these moments. We want to know how far that prediction can be trusted, and to turn it into a decision rule. The decisions are concrete. Should a desk accept, reject, or abstain on a claim, given that a false confirmation is far more costly than saying "we can't tell"? When no claim is given, how precisely can a recording be placed? For anyone planning to record on purpose, how long must you record at a given place to have, say, a 90 % chance of hearing enough aircraft to be sure? And are some places and hours simply uninformative?

Each part of the problem maps to a tool from class. How often aircraft pass near a point is a count question, so we will fit Poisson, negative binomial and latent-class models to the flight archive. How long one waits for the first close pass is a timing question, so we will fit exponential, Weibull and gamma-mixture models with censoring. The chance that a passing aircraft is actually heard depends on distance, altitude, aircraft type and background noise; we will estimate it with logistic regression and choose among competing models by cross-validation, holding out whole recording sites. To know how often the method would wrongly confirm a false claim, we will use simulation: synthetic recordings built from real flight tracks, and permutation tests that score the same recording against wrong times and places. Competing detection models will be compared with an A/B test on held-out sites. The output is a set of decision rules backed by these estimates: a confirmation threshold that keeps false claims under a chosen rate, and a recording-length rule that reaches a target chance of success.

**Data.**
- **Recordings:** Eclipse Soundscapes, a NASA-supported citizen-science project in which volunteers left AudioMoth recorders outdoors at more than 100 US sites on April 8, 2024. Each recording has a reported location and start time, which serve as ground truth. https://zenodo.org/communities/eclipsesoundscapes
- **Flight positions:** the adsb.lol archive, a free daily record of aircraft positions worldwide. https://github.com/adsblol/globe_history_2024
- **Synthetic recordings** rendered from real flight tracks, where the answer is known exactly.

## How the brief answers the course requirements

| Requirement | Where the brief answers it |
|---|---|
| A decision-making problem | Accept, reject or abstain on a place-and-time claim; how long to record; which places and hours are worth using. |
| Regression, learning, simulation, optimization | Count and timing regressions; logistic regression with cross-validated model choice; Monte Carlo and permutation simulation; an A/B test; thresholds and recording lengths chosen to meet a target error rate or success probability. |
| Interesting question, personally relevant | [One sentence on why this matters to you.] |
| Gather or simulate data | Two public datasets plus simulated recordings with exact ground truth. |
| Proof of concept, not a full system | The goal is to show the idea holds on real recordings and to measure its error rates, not to ship a product. |
| Pitch to an investor, executive or reviewer | The newsroom verification desk is the client. The slides below are built as that pitch. |

## Slide plan (final presentation)

The talk follows the course's "summoning" brief. We are senior data analysts recruited by a newsroom verification desk (the organization). The mission is verifying user-generated audio and video (the topic), and the inquiry is whether aircraft sounds can confirm where and when a recording was made. The data comes from public flight broadcasts and citizen-science recorders (the data source).

1. **The mission.** A short clip with a claim ("filmed here, at this time"). What the desk has to decide and what a wrong call costs. *Requirement: a decision-making problem, stated to a client.*
2. **Why aircraft.** The pitch of an engine drops as a plane passes. One spectrogram, one flight track. Low planes are common, heard briefly, and logged publicly. *Requirement: an interesting question.*
3. **The data.** Volunteer recorders across the US and a flight archive. A map of sites and one day of low-altitude traffic. Note what is known exactly and what is only reported. *Requirement: gather data; describe the dataset.*
4. **How often aircraft pass.** Count models: Poisson against negative binomial and latent classes. One plot of observed against fitted counts. What it means: some places are busy, most are not. *Requirement: regression (counts).*
5. **How long you wait.** Timing models with censoring. A survival curve: chance of at least one close pass after T minutes. *Requirement: regression (timing).*
6. **When a plane is actually heard.** Logistic regression on distance and altitude. A ladder of candidate models, chosen by cross-validation with whole sites held out. One curve: chance of hearing a plane against distance. *Requirement: learning, model selection.*
7. **Scoring a claim.** Plain-language view: predicted aircraft against heard aircraft, summed into one likelihood score. A map of that score around the true place. *Requirement: the analytic core, explained simply.*
8. **How often it would lie.** Simulation and permutation tests: the same recording scored at wrong times and places. False confirmations against misses. *Requirement: simulation; honest error rates.*
9. **Testing a better model.** A/B test of two detection models on held-out sites. Report the result even if it is a draw. *Requirement: A/B testing.*
10. **The decision rules.** (a) Confirmation threshold against false-claim rate. (b) Recording length against chance of success. (c) Where and when the method works, and where it does not. *Requirement: insights that help a decision.*
11. **What we can and cannot claim.** Small number of sites, ground truth reported by volunteers, one region. What it would take to become a product. *Requirement: proof of concept, honest limits.*
12. **Recommendation to the client.** Use it as evidence for or against a claim, never alone; abstain when traffic is thin. Next steps. *Requirement: a recommendation to the executive.*

Backup slides: model tables with fit statistics; comparison with other public tools that attempt the same idea.
