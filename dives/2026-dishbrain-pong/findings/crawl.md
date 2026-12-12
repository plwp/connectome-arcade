# Worm with a body: can the wiring make it crawl?

9 December 2026. **This is an exploration with a plan written down before the runs, not a
registered result of the Pong dive**, and nothing here changes that dive's answer. Sections 1 to 4 were
committed before any run was made; section 5 onwards was written after. Everything here is a simulation.
Nothing here is about the living animal.

The worm that played Pong in this dive is a network of 299 spiking neurons wired as the published
C. elegans connectome, with the published junctions from motor neurons onto the body's muscles. On the
replay page its neurons flash but nothing moves because of them, and the worm let loose on that page is
worm-sim's (Seth Miller and contributors), which crawls because of rules built into it by hand. The question
here is narrower. Give our 299-neuron model a body, the same body worm-sim uses, and does it crawl?

## 1. What is already known

Read before the plan was written. Each item is from the paper's own text unless marked.

- **Boyle, Berri and Cohen 2012** (Front. Comput. Neurosci. 6:10). A rod-and-spring body on agar or in
  water, driven by a model of the forward motor circuit. What makes it undulate is stretch sensing: the B-type
  motor neurons are bistable switches set by the bend of the body near them, and these are "the fundamental
  oscillatory mechanism". AVB gives steady input that switches the circuit on. There is no central pattern
  generator and no head oscillator. Muscles are leaky integrators with a time constant of 100 ms (Table 3).
  Drag on agar is 3.2 x 10^-3 kg/s lengthwise (after Niebur and Erdős 1991) and 128 x 10^-3 sideways, a ratio
  of 40; their own estimate is 30 to 40 (section 2.1). It crawls at about 0.5 bends a second. They did not
  try it with no stretch sensing at all.
- **Wen et al. 2012** (Neuron 76:750). In the animal: holding the front of the body in a curved channel
  bends the part behind it the same way, flipping the channel flips the tail, and silencing the cholinergic
  motor neurons in the held stretch stops this. B-type motor neurons carry the signal, a chain of reflexes
  from a rhythm that starts near the head. This is what the stretch rules in the models stand on.
- **Izquierdo and Beer 2018** (Phil. Trans. R. Soc. B 373:20170374). The head circuit (SMD, RMD) and six
  repeating units of the ventral cord are taken from the connectome; the strengths and other unknowns were
  found by evolutionary search, aiming at 0.22 mm/s on agar. Same muscle time constant and drag as Boyle's.
  Switching off the B-neurons' stretch feedback stopped every solution.
  **Olivares, Izquierdo and Beer 2021** (Front. Comput. Neurosci. 15:572339) left stretch sensing out and
  found, again by search, ventral cord circuits that pass a wave head to tail on their own. In both, the
  wiring gives the shape of the circuit; the search gives it the numbers that make it work.
- **OpenWorm's c302 with Sibernetic** (Gleeson et al. 2018, Phil. Trans. R. Soc. B 373:20170379). The
  forward crawling example injects periodic current into the head muscles; its "hypothetical" pattern
  generator is periodic current into DB1 and VB1 plus steady current into AVB, with an added link between
  neighbouring B neurons standing in for stretch sensing. The body crawls and swims in Sibernetic under
  imposed sine-wave muscle activation (Palyanov, Khayrulin and Larson 2018). No published run makes it
  crawl from the connectome alone that we found.
- **worm-sim** (the task's notes, 9 December 2026; vendor/worm-sim/README.md). Cook 2019 wiring, graded
  neurons, this same body. It crawls, at about 0.18 body lengths a second, with a hand-built head rhythm,
  the stretch rule on the B and A motor neurons, added mutual inhibition between the forward and backward
  command neurons, and a rule for the omega turn.

So the general question, whether a wiring model with a body can crawl, has an answer: yes, every time it has
been done, with stretch feedback, or with numbers found by search, or with the rhythm put in by hand. **Nobody
we found gets a crawl from wiring alone.**

**What the living worm does on agar.** Fang-Yen et al. 2010 (PNAS 107:20323, Table 1): crawling on agarose,
0.30 bends a second (± 0.02) and a wavelength of 0.65 body lengths (± 0.03). (The task's note says 0.4 a
second; the paper's crawling figure is 0.30, and the replay page's drawn worm, set at 0.4, sits between it and
Boyle's 0.5.) Cronin et al. 2005 (BMC Genetics 6:5, Fig. 5): forward speed 0.20 mm/s at 0.36 bends a second
and a wavelength of 0.62 body lengths; at about 1 mm long, about 0.2 body lengths a second. Drag ratios
reported for agar run from about 10 (Shen et al. 2012, Biophys. J. 102:2772) to 40 (Boyle), and Rabets et
al. 2014 find drag on gels is not proportional to speed, so no single ratio holds. No experiment we found
measures a body-wall muscle time constant; the 100 ms all the models use is a modelling choice.

**What our model lacks**, plainly:

- **No stretch receptors.** The wiring table has no proprioception; every model that crawls adds it.
- **Spikes where the animal mostly has graded signals.** Most C. elegans neurons were long thought to have no
  classical action potentials (Goodman et al. 1998 on ASER and 42 others); some do spike (Liu et al. 2018,
  Cell 175:57, on AWA). Ours all spike, with parameters from a model of the fly (Shiu et al. 2024).
- **Crude synapses.** Every GABA sender inhibits and every other sender excites; a gap junction is an
  excitatory connection each way, not a current that flows both ways by voltage; every synapse weighs 2 mV.
  No neuromodulators, no peptides, no extrasynaptic signalling.
- **No noise and no learning in these runs**, and nothing tuned to crawl: no number in the network was set
  by looking at a body.

## 2. The body, the muscles, and where each number comes from

Code: `src/dives/pong/crawl.py`; tests: `tests/pong/test_pong_crawl.py`, written with the code and passing
before any run.

**The body is worm-sim's**, `PhysicsWorm` from `viewer/vendor/worm-sim/body.js`, ported to Python line for
line. A test runs the JavaScript under node and the port beside it for 600 updates of a travelling wave of
activation, and holds every node to within a millionth of a unit. It is a chain of 35 points 6 units apart (34
segments; 204 units is one body length). It has no mass: each point moves at the speed the forces on it
set, against drag that is 30 times larger sideways than lengthwise. Each of the 33 joints is pulled toward a
target angle of 0.4 x (belly - back) / (belly + back + 0.6) radians, from the activation of the muscle row
under it (24 rows from nose to tail). Bending is all the muscles do; the only thing that turns bending into
travel is the drag being lopsided. It is stepped as worm-sim steps it, 60 ticks a second and four updates a
tick.

Two things about this body need saying plainly. Its clock is worm-sim's: how fast it straightens and how far
it slides in a second are set by worm-sim's stiffness and step, chosen so its own worm crawls at about the
right speed, not by measured mechanics of the animal. And its drag ratio of 30 sits inside the range
measured for agar (section 1), not on one measurement; a second run of every setting uses 40, the
ratio of Boyle, Berri and Cohen's agar coefficients.

**The muscles** are fed by the published neuromuscular junctions (`viewer/build/worm_muscles.csv`, from
OpenWorm's c302 tables, as the replay page already uses). As in worm-sim, each junction is weighed by its
count over the total excitatory count onto its muscle cell, so a lightly innervated head muscle still pulls.
Acetylcholine contracts. GABA (the DD and VD neurons) relaxes, and can bring a muscle down to rest but no
lower. Other transmitters (glutamate, dopamine, serotonin alone, FMRFamide, or none given: 47 of the 564 rows) are
left out. Left and right muscles of a quadrant are added, since the worm crawls on its side and only back
against belly bends it in the plane of the agar. A quarter of each row's drive spreads to its neighbours
(worm-sim's figure, after Liu et al. 2006 on muscle gap junctions). Activation follows the drive with a time
constant of 100 ms, as in Boyle, Berri and Cohen 2012 and Izquierdo and Beer 2018 (a modelling choice; section 1), where worm-sim uses 75 ms, and is scaled as worm-sim's (gain 7,
where the bend saturates).

How spikes become drive is ours, since the dive's neurons spike and worm-sim's are graded: a motor neuron
firing **50 times a second or more counts as fully on**, and below that in proportion. That number is a
choice, not a measurement, so every setting is also run at 12.5 and at 200.

**The network** is the Pong worm exactly (`dives.spiking.brains.worm`; a test holds it to that): 299 leaky
integrate-and-fire neurons with the parameters of Shiu et al. 2024, 2 mV per synapse, GABA senders
inhibitory and every other sender excitatory, a gap junction as an excitatory connection each way, 0.2 ms
steps, no learning, and no background noise. **Drive** is pulses of the dive's own stimulation size
(68.75 mV onto the membrane, enough to fire a resting neuron), at random times, independently for each
driven neuron, at a set average rate.

**Stretch sensing, the labelled extra.** The wiring has no stretch receptors. Every published model that
crawls adds them (section 1), so the last arm gives our model worm-sim's rule, unchanged in its constants
(`vendor/worm-sim/connectome.js`), for the B-type motor neurons that drive forward crawling (DB1 to DB7, VB1
to VB11): each senses the bend of the body just in front of its first muscle (0.06 of a body length ahead,
averaged over 0.06), switches on when that bend passes 0.03 toward its own side and off when it passes 0.03
the other way, tires after 70 ticks on and then rests 60. The ones sensing in front of 0.2 of the body read
the head's bend (its first 0.12). A neuron that is on gets +68.75 mV pulses at 100 a second; one that is off
gets -68.75 mV pulses at the same rate (the 100 is ours; worm-sim's is a graded push of 3 against a range of
about 10). Optionally, worm-sim's **head rhythm** too: the head motor neurons (SMDD, RMDD on the back, SMDV,
RMDV on the belly) alternate on a clock, a half-swing ending after 60 ticks, or after 45 once the head has
bent 0.1 toward that side. This is a hand-built oscillator; it is in only one arm, labelled. Our version is
forward-only: no reversals, no omega turns, no mutual inhibition of the command neurons.

## 3. The runs, the measures and the predictions

Code: `src/dives/pong/crawl_runs.py`. Every closed-loop run is 35 seconds; the first 5 are left to settle
and the measures are read over the last 30.

**The arms.**

| Part | Arm | What drives the network | Extras |
|---|---|---|---|
| (a) | `a` | nothing | none |
| (b) | three recordings | the spikes the worm fired while playing Pong, played into the muscles open loop: the registered second-pass session the page shows (`worm.straight.stim.s201`) and the exploration's best worm with and without learning (`worm.headsensors.stim.s9700`, `.frozen.s9700`), all 20 minutes of each | none |
| (c) | `c_avb_R` | pulses to the forward command neurons AVBL and AVBR at R a second | none |
| (c) | `c_head_R` | pulses to the eight head motor neurons (SMDD, SMDV, RMDD, RMDV, left and right) at R a second, both sides alike | none |
| (d) | `d_stretch_R` | as `c_avb_R` | B-type stretch sensing |
| (d) | `d_stretch_head_R` | as `c_avb_R` | B-type stretch sensing and the head rhythm |

R is 10, 30, 100 and 300 pulses a second.

**Wiring.** Each closed-loop arm and rate runs on the real wiring five times (pulse seeds 0 to 4) and on 49
shuffled wirings, one each. A shuffle keeps every connection's sender, sign and strength and deals out its
receiver again: chemical connections' receivers are permuted among themselves, so every neuron keeps how
many connections it sends and receives; gap junctions are re-paired from the same ends and kept two-way; no
neuron connects to itself. The muscle junctions are not touched. So a shuffle is a network with the same
neurons, the same muscles, the same drive and the same amount of wiring, but not the worm's. For (b) the
wiring is in the recording, so the control is different: the 97 neurons with muscle junctions swap
junctions at random (49 times), so the same spike trains land on the wrong muscles.

**Sensitivity**, real wiring, seed 0, every closed-loop arm and rate: drag ratio 40 instead of 30, and
full-on rate 12.5 and 200 instead of 50.

**Positive control.** worm-sim itself (graded neurons, its stretch rule, head rhythm and command inhibition)
on the same body, five seeds, 35 seconds, measured the same way. It is known to crawl on this body (about
0.18 body lengths a second, from the task's notes); if the measures below did not call it a crawl, they would
be wrong.

**Measures** (`crawl.measure`, `crawl.wave`).

- *Forward speed*: at each tick, how far the body's centre moved along the line from its centre to its
  head; summed, in body lengths a second. Positive is forward; a body that slides sideways or backs up
  scores zero or less.
- *Undulation frequency*: the peak, between 0.05 and 3 a second, of the bend's power summed over the 33
  joints.
- *Whether a bend travels, and which way*: each joint's complex amplitude z at that frequency. A bend that
  travels head to tail reaches each joint a little later than the one in front, so z turns steadily one way
  down the body; the amplitude-weighted turn between neighbours gives the direction and, over the body's
  length, the wavelength. A standing wave (the body flexing in place) has every z on one line: the index
  1 - |sum z^2| / sum |z|^2 is 0 for that and 1 for a pure travelling wave. Called **head to tail** (or tail
  to head) when the index is at least 0.5, the bend turns through at least a quarter cycle along the body,
  and at least half the joints move with a quarter of the largest amplitude or more; **standing** when it
  moves enough but fails the first two; **local** when it fails the third; **none** when nothing moves.
- *Bend size*: root mean square of each joint's bend, averaged over joints.

**What counts as a crawl.** A run crawls when its forward speed is at least 0.05 body lengths a second, a
bend travels head to tail, and the undulation is between 0.05 and 2 a second. 0.05 is about a quarter of the
published speed (below), chosen low so that a slow but real crawl is not missed.

**Decision rules.** An arm at a rate *crawls* when at least three of its five real-wiring runs crawl. The
crawl is **credited to the wiring** only if, besides, the real wiring's median forward speed is above the
95th percentile of the 49 shuffles'. If shuffled networks crawl as well or better, the crawl belongs to the
drive and the extras, not to the worm's wiring. For (b), a recording *crawls* if the whole 20 minutes is
called a crawl, and its 30-second windows are also counted, against the share of windows that crawl in the
49 relabelled replays; with about 40 windows a recording, a few crawling windows by chance are expected and
are not a finding.

**What the living worm does**, for comparison only (no pass or fail rides on matching it): on agar about 0.2
body lengths a second, 0.30 to 0.36 bends a second, a wavelength of 0.62 to 0.65 body lengths (section 1).

**Predictions, written before any run.**

| Part | Prediction | How sure |
|---|---|---|
| (a) | No spike at all, and a body that does not move. The model has no noise and its resting potential is below threshold. | Certain (a test already holds it) |
| (b) | No recording crawls over its 20 minutes; crawling windows no more common than in the relabelled controls. The dive fed the worm through its head sensors; nothing in it asks the ventral cord to alternate. Expect twitches and bends that come and go, with no wave. | 90% |
| (c) `c_avb` | No crawl at any rate. AVB's gap junctions reach the B-type motor neurons on both sides alike, so back and belly should contract together and cancel, or hold a fixed bend. | 80% |
| (c) `c_head` | No crawl at any rate: a head driven on both sides at once has no reason to swing. | 90% |
| (d) `d_stretch` | No sustained crawl at any rate. The stretch rule passes a bend backward, but something has to start one, and with drive alike on both sides nothing in the network should. Perhaps a single bend that runs down the body and stops. | 60% |
| (d) `d_stretch_head` | Crawls forward at one rate or more, at a speed within a factor of two of worm-sim's on the same body, **and the shuffled wirings crawl about as well**, so the crawl is not credited to the wiring. The head clock and the stretch rule are worm-sim's mechanism for crawling; with both handed over, the wiring between them should matter little. | 70% that it crawls; 70% that the wiring is not credited |
| control | worm-sim crawls by these measures, head to tail, near 0.18 body lengths a second. | 90% |

If (c) crawled, with the wiring credited, that would be the surprise worth having, and it would be checked
on fresh seeds before anything was said about it.

## 4. What this cannot show, whatever happens

- **A body this simple can make a crawl or prevent one for reasons of its own.** Its stiffness and clock are
  worm-sim's, tuned for worm-sim's worm. A null here could be the body's fault; so could a crawl. The
  shuffled wirings share the body, which is what lets the comparison say something about the wiring.
- **The model is not the animal.** Its neurons spike where most of the worm's are graded; its gap junctions
  are excitatory connections; it has no neuromodulators, no extrasynaptic signalling, no stretch receptors
  (except as the labelled extra) and no noise. Its synapse signs are a rule of thumb (GABA inhibits,
  everything else excites). A model this far from the animal failing to crawl says nothing about whether
  the wiring "contains" crawling; it says this model of it does not.
- **No fluid.** The body crawls on a surface that only resists sideways slip more than lengthwise slip. No
  swimming, no Sibernetic-grade mechanics.
- **The drive is crude.** Constant random pulses to AVB, or to the head, stand in for whatever drives
  forward crawling in the animal. Rates between those tried are not tried.
- **Nothing here is about the living animal.**

## 5. What happened

*Written after the runs (10 December 2026). Rows: `findings/data/crawl_rows.jsonl` (1,121 runs);
summary: `findings/data/crawl_summary.json`; follow-ups: `findings/data/crawl_followup.jsonl`; chart:
`findings/charts/crawl/crawl.png`.*

**The short version: the dive's worm model does not crawl.** Left alone, nothing happens. Fed its own Pong
spikes, it holds a fixed, lopsided curl. Driven through its forward command neurons, it holds a curl again,
at every rate. Given worm-sim's stretch rule and head clock, its head swings and its body stays curled. In
that arm a few shuffled wirings do crawl (15 of 196 runs, from 5 of the 49 shuffles), so nothing here
favours the real wiring; one wiring not crawling where a tenth of shuffles do is not evidence that it is
worse. Only with a third hand-made piece, an inhibition between the forward and backward command neurons
of the kind worm-sim adds, does the model move forward at a worm's speed, and then it goes round in a
circle. Most shuffled wirings given the same three pieces move forward too, more slowly.

![The bend along the body over 30 seconds (left) and the body every half second (right)](charts/crawl/crawl.png)

*Left: each row of colour is a place on the body, head at the top. A bend that travels head to tail shows
as stripes running down and to the right, as in worm-sim's (top). Horizontal bands are a body holding one
shape. Right: the midline every half second, fading in from the start, head dotted.*

**The positive control worked.** worm-sim on the same body crawled head to tail in 4 of 5 seeds, at 0.20 to
0.22 body lengths a second in the three seeds where it did not reverse (0.09 and 0.12 in the two where it
spent 17% and 12% of the time backing up). It swung 0.63 times a second, with a wavelength of 1.1 body
lengths. The animal does 0.2 body lengths a second, 0.30 to 0.36 swings and 0.62 to 0.65 body lengths, so
worm-sim on this body is about the right speed with a wave twice as fast and nearly twice as long. The
measures call a crawl a crawl.

**Against the predictions.**

| Part | Predicted | What happened |
|---|---|---|
| (a) nothing | No spike, no movement | As predicted: no spike in any of the 54 runs, real or shuffled |
| (b) Pong recordings | No crawl, no more crawling windows than the controls | As predicted. Over 20 minutes all three move forward at 0.000 body lengths a second; 0 of 117 half-minute windows crawl, and 0 of 5,733 in the 147 relabelled replays. The body takes a lopsided S and holds it, with a slow standing flex (the straight session's dominant period is 18 seconds) |
| (c) `c_avb` | No crawl at any rate | As predicted. 0 of 20 real runs and 0 of 196 shuffled ones crawl. Forward speed 0.002 to 0.006: a fixed curl that creeps |
| (c) `c_head` | No crawl | As predicted. 0 of 20 and 0 of 196. Bends are tiny (RMS 0.002 to 0.012) |
| (d) `d_stretch` | No sustained crawl | As predicted. 0 of 20 and 0 of 196. A bend swings 0.43 to 0.47 times a second but only in part of the body ("local" in 18 of 20 runs), with no progress |
| (d) `d_stretch_head` | Crawls at one rate or more, wiring not credited | **Half wrong.** The real wiring crawls at no rate: 0 of 20 runs, all standing waves, 0.02 body lengths a second, curled in a C. Shuffled wirings crawl in 15 of 196 runs (four of the 49 shuffles crawl at nearly every rate, at 0.05 to 0.13 body lengths a second with wavelengths of 0.4 to 1.5). The wiring is not credited, as predicted, but for the opposite reason: the real wiring did worse than some shuffles |
| control | worm-sim crawls near 0.18 | As predicted: 4 of 5 seeds, 0.20 to 0.22 when not reversing |

**Sensitivity.** Drag ratio 40 instead of 30, and full-on rates of 12.5 or 200 instead of 50, changed
nothing that matters: 0 of 48 sensitivity runs crawl, the fastest at 0.021 body lengths a second.
*(Found in review, 11 December 2026.)* Only 32 of the 48 tell us anything. A muscle's drive is worked out
on each sixtieth of a second, where one spike is already "fully on" at a full-on rate of 50 and at 12.5
alike, so the 16 runs at 12.5 are the base runs over again, spike for spike. For the same reason "below
that in proportion" in section 2 is not what the code does: within one tick the drive is all or nothing
below about 60 a second. Also in review: the bend size reported as a root mean square is the mean
distance from the mean, about a tenth lower for a smooth wave; it is used only to describe.

**Why the real wiring stands still: the backward circuit comes on with the forward one.** *(Looked at after
the runs; not a registered result. The firing rates of single neurons in this paragraph and the size of
the circle below were read off at the time and are not in the stored files; the fall in the mean rate
from 18 to 6 is.)* In the model every synapse that is not GABA excites, and nothing
inhibits the backward command neurons when the forward ones fire. Driving AVB at 30 a second in the
stretch-and-clock arm, the real wiring's backward command neurons AVA fire at 155 a second, more than AVB
itself (107), and the backward motor neurons DA and VA at 60 to 70, with AS at 50: muscles on the back and the
belly are pulled at once, along the whole body, and the B-type wave that the stretch rule tries to pass down
cannot bend it. In two of the shuffles that crawl, the A-type motor neurons fire at 15 to 25. worm-sim
meets the same problem and says so in its code: the connectome does not contain the forward-backward
inhibition that the animal shows, so it adds it by hand.

**Follow-up, not registered** (decided after seeing the above; 5 seeds and 49 shuffles each, the stretch and
clock arm at 30 a second):

| Follow-up | Real wiring | Shuffles |
|---|---|---|
| + mutual inhibition between AVB, PVC and AVA, AVD, after worm-sim (20 synapses each way: our figure, tried at this one value; worm-sim's is 15 in its own units) | Crawls in 4 of 5, narrowly (the wave spans 1.86 to 1.89 where 1.57 is needed; the fifth run 1.40): 0.20 to 0.23 body lengths a second, 0.67 swings a second, wavelength 3.1. **It goes round in a circle about two body lengths across** (chart, bottom) | 35 of 49 crawl; median 0.13, and 27% are at least as fast as the real wiring |
| A-type and AS muscle junctions cut instead | 0 of 5: 0.01, bends local | 7 of 49 |
| Both | Moves forward at 0.19 in all 5 but the bend is a standing one (not a crawl by the registered rule) | 24 of 49 |

With the inhibition, AVA falls silent, DA, VA and AS go quiet, and the network's mean rate drops from 18
to 6 spikes a second. Cutting only the A-type junctions does not free the body, so the co-contraction is not
the whole story: AVA's excitation reaches well beyond its own motor neurons. With three hand-made pieces
(a stretch rule, a head clock and an inhibitory link), the model moves at a worm's speed. Its bend is five
times longer than the animal's and it circles. Most networks with the same neurons and muscles but
someone else's wiring move forward too (35 of 49 against 4 of 5), though at about two thirds of its speed
(median 0.13 against 0.21); by the rule set beforehand that is not enough to credit the wiring.

## 6. What it adds up to

Our 299-neuron spiking worm, given worm-sim's body, does not crawl on its own, and does not crawl with the
stretch sensing and head rhythm that make worm-sim crawl. It moves forward only when worm-sim's third
addition, the mutual inhibition between forward and backward command neurons, is put in too, and then it
circles. In none of these is the crawl shown to be the wiring's: with the first two pieces only shuffled
networks crawl, and with all three, 35 of 49 shuffled networks crawl against 4 of the real wiring's 5
runs. The real wiring is the faster (0.21 against a median of 0.13), but not beyond the fastest twentieth
of shuffles, which is what was asked of it beforehand. That matches what the published models say they needed (stretch
feedback, or numbers found by search, or a rhythm put in) and adds one item for a spiking model with signs
by transmitter: something has to keep the backward circuit quiet while the worm goes forward, and in this
model the wiring does not.

What this does not say: that the wiring "cannot" crawl. A model with graded neurons, measured signs, gap
junctions as currents and real stretch receptors might. This one, whose numbers were set for Pong, does
not. Nothing here is about the living animal.

**The replay page is unchanged.** The task allowed a second mode of the loose worm, driven by the model,
"if there is something to show". The model on its own holds a curl, and the only setting in which it moves
needs three of worm-sim's hand-built pieces and goes in circles. Showing that as "driven by the model" would
credit the model with what those pieces do, so no mode was added. The chart above shows what it does.
