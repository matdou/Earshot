# How the Doppler test works

An aircraft at position **S(t)** (from ADS-B) is heard by a microphone at **O**. Sound emitted at time t_e arrives at
t_r = t_e + |S(t_e) - O| / c (c ≈ 343 m/s), with frequency

    f_obs(t_r) = f0 · ρ(t_r),    ρ = 1 / (1 - v_r / c),    v_r = radial speed of the aircraft towards O

- **ρ(t)** depends only on the track and the candidate position O. It is known for every candidate place and start
  time.
- **f0** is unknown:
  - propellers and rotors: blade passing frequency = RPM × blades / 60. It is searched within a range per aircraft
    type (`earshot.adsb.blade_pass_range`), with harmonics h·f0.
  - jets: one fan / compressor tone, searched over a wide band.
- In log frequency, ln f_obs = ln f0 + ln ρ(t). The curve has a fixed shape, and f0 only moves it up or down. So the
  test slides the predicted curve vertically over the spectrogram and keeps the best f0.

**Score of one flight.**
1. Brightness: B = mean log power along h·f0·ρ(t), on the frames where the aircraft is within range.
2. Take the maximum of B over f0.
3. Compare it with the same flight seen from 8 positions on a 1.5 km ring around O:
   z = (B(O) - mean_ring) / max(sd_ring, floor).

**Detection.** A pass counts as detected when z is above a threshold. That threshold is set so that random moments
of the same recording pass it about 5 % of the time.

**Overall score.** Detected and missed passes enter a log-likelihood ratio. The ratio is compared with the same
recording at wrong places and wrong times, which gives the p-value.

Code: `earshot/score.py` (`predict_curve`), `earshot/locate.py` (`flight_zs`), `earshot/evidence.py` (likelihood
ratios).
