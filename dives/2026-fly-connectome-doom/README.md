# Can a fly's wiring diagram, plugged in where Cortical Labs puts a dish of neurons, dodge fireballs in Doom?

A research spike. The published wiring diagram of a fruit fly's brain (FlyWire) is run as a spiking
model and placed behind the programming interface Cortical Labs sells for its CL1 neuron cultures, so
that a game written for a CL1 plays against the fly model instead. The game is Doom's `take_cover`
scenario. The question is whether the fly model steers better than random, and whether the wiring is
the reason.

Status: **run 4 December 2026; read-out in [`findings/readout.md`](findings/readout.md).** Pre-registered
the same day in pull request #121, before the fly model had been run on the game. The text below the
amendments is the pre-registration as written, apart from this status paragraph. **Amendment 3 (learning
arms: fly, worm and a simulated dish culture) was registered before any of its test-seed
episodes. Amendment 4 corrects section 4's claim that an episode is fully determined by its seed.
Amendment 5 records the learning run, an adversarial review of it, and what in amendments 3 and 4 turned
out to be wrong. Amendment 6 (8 December) corrects two rules of the model to the published ones, found
wrong in a review of pull request #121, and registers a rerun of the first run's arms before any of its
test-seed episodes. Amendment 7 records that rerun and corrects statements a review of the read-out
disproved. Amendment 8 (9 December) registers a third learning pass before any of its
test-seed games. Amendment 9 (10 December) records that pass as it ran.**

## Amendment, 4 December 2026: plumbing changed after pre-registration, nothing else

**After pre-registration, before any test-seed episode with neurons.** (That timing is this document's
own account and cannot be checked from the history: see amendment 7, item 5.) Three changes were needed to make
the run finish on a busy machine. None touches the encoder, the model, the channel map, the decoder, the
seeds, the arms or the decision rules.

1. The model is built at the simulator's first read from a prebuilt cache, not when the source opens.
   cl-sdk gives a source 15 seconds to open and the whole-brain load exceeded it under load. A unit test
   checks that the cached network spikes identically to the uncached one.
2. In accelerated time cl-sdk 1.0.0 waits 0.1 seconds of wall clock for each tick of data. The model needs
   about 0.15 seconds a tick. The harness wraps the simulator's private wait function to allow ten minutes
   (`play._patient`). It changes no data and has no meaning on a CL1, but it does reach into the SDK's
   internals.
3. Episodes are written to disk as each batch finishes, and the simulator is opened before the game.

One fly-model episode was run on pilot seed 2000 to check the path end to end (442 tics) before the
50 test seeds were run. The first attempt at the test-seed run stalled on change 1 and wrote no episode.

## Amendment 2, 4 December 2026: after an adversarial review

**After the three primary arms had been scored.** A fresh reviewer, told to break the inference and not to
check the sums, read the code and the first results. Nothing pre-registered was changed or rerun: the 50
seeds, arms, encoder, channel map, decoder and decision rules stand, and the verdicts in the read-out are
scored as written. What the review found, and what was added because of it, all labelled exploratory:

1. **H2's control is too weak to carry its claim.** Shuffling every connection's target destroys the
   convergence a signal needs to travel at all: the shuffled read-out never spiked, so `fly_shuffled` is
   `still` on every seed. H2 therefore shows that a pathway exists, not that the arrangement of the wiring
   matters. Added: `fly_lateral`, in which every connection keeps its pathway and strength but lands on the
   left or right member of its target type at random (`connectome.lateral_shuffled`, seed 1809), on the same
   50 seeds.
2. **H3 is not specific to DNa02.** Any read-out whose left-right balance follows the stimulated side would
   pass or fail it on sign alone. Added: a count of how many descending-neuron types fire more on the
   opposite side in the probe (`explore.py`).
3. **The input event is not the published model's.** Section 2 says "Shiu et al.'s equations and parameters
   unchanged" apart from three listed differences. There is a fourth, not intended: the published model adds
   each input event to the membrane voltage, forcing a spike; `lif.py` added it to the synaptic variable, so
   the input neuron fires 2 to 3 ms later and inhibition can stop it. The game run used the unintended form.
   Added: the probe repeated with the published form, synchronous and as independent Poisson events
   (`explore.py`). The game was not rerun with it.
4. **The DNa01 pool holds two neurons a side** because the annotation table carries the name under two
   naming schemes. It affects only the secondary four-type decoder. Left as registered.
5. **Not in the text above:** a fractional pulse count is carried to the next tic, and the pulse count is
   per side (both of a side's channels get the same burst).
6. Comparisons added to the table, exploratory: each fly arm against `still`, `fly_mirror` against `random`
   and `cl_random`, `fly_steer4` against `fly`.

The review's text is kept with the run's records, not in git.

## Amendment 3, 4 December 2026: learning arms, pre-registered before any of their test-seed episodes

**Written before any learning arm has played a test seed (1 to 50).** Pat, 4 December 2026,
after the first run showed nothing learns: "Can we put in a spiking neural network source?"; then "Fly and
worm brains in learning mode."; then, on the closest thing to an organoid in software, "Yeah now I kinda want
to reproduce their result in software. And with a fly brain." This amendment adds arms whose connections
change with experience. The first run's arms, seeds, encoder, pulses, decoder window and statistics are
untouched. **Everything here is a simulated network. No living neurons, no CL1, no Cortical Labs account, no
spend.**

### A3.1 Three brains, each a source behind the same API

Each brain is registered with `cl.sim.set_simulator_data_source`, as the fly model was, and is played by the
first run's game program: same eye, same pulses on channels 9, 10 (left) and 14, 13 (right), same four-tic
decoder. All three use the first run's integrate-and-fire neuron and its parameters [5]; the code is
`src/dives/spiking/`, built to be reused by the Pong reproduction. The engine is compiled
(numba) and a unit test holds it to the first run's engine spike for spike.

| Brain | What it is | Pulses go to | Read-out | Connections that can change |
|---|---|---|---|---|
| **Fly** | the first run's FlyWire model, 138,639 neurons, unchanged | LPLC2 and LC4, by side (first run's table) | DNa02 left against right (first run's primary decoder) | the 1,654 excitatory connections on paths of at most two steps from the looming detectors to DNa02 |
| **Worm** | the *C. elegans* hermaphrodite wiring: 299 neurons, 2,266 chemical connections, 563 gap junctions [28] [29] | 9 / 14: ASHL / ASHR; 10 / 13: ADLL and AWBL / ADLR and AWBR | 49 / 54: the head motor neurons SMDD, SMDV, RMD, RMDD, RMDV, left members against right members (5 a side) | all 2,190 excitatory chemical connections |
| **Simulated culture** | 4,000 neurons scattered at random on a flat sheet one electrode array wide, 80% excitatory | every neuron within 0.45 of an electrode spacing of the stimulated electrode | electrodes 49, 50, 51, 57 against 54, 53, 52, 62 (the first run's secondary decoder's channels), each hearing the neurons within 0.45 of a spacing | all excitatory-to-excitatory connections (about 153,000) |

**Worm: what the approximation is.** Most worm neurons do not fire all-or-none spikes; they signal with graded
potentials. Goodman et al.: the neuron ASER "fails to generate classical Na+ action potentials" [30]; Lockery
and Goodman: this probably renders "codes that are based on classical, all-or-none action potentials
unworkable" [31]; the known exception is AWA [32]. **This dive runs the worm's wiring with spiking neurons
anyway**, so that all three brains share one neuron model and one learning rule. A spike here stands for a
burst of graded activity; it is not a claim about worm physiology. OpenWorm's own c302 offers the same kind
of simplification as its simplest level ("LIF cells; spike triggered synaptic transmission for all
connections") [36], and others report that worm neurons "do not appear to be characterized by standard
spiking neuron models" [37]. Details: a chemical synapse is inhibitory when its sender is one of the 26
neurons of the six classic GABA classes (RME, AVL, RIS, DVB, DD, VD) and excitatory otherwise [33], which
ignores GABA found in further cell types and inhibition by acetylcholine or glutamate; a gap junction is one
excitatory connection each way; each synapse is worth 2.0 mV (rule below). The table names 300 neurons (CANL
and CANR make no synapses); one more has no connection to another neuron once the nine non-neuron entries are
dropped, leaving 299.

**Worm: why these neurons.** ASH is the worm's main nociceptor: "this neuron might be functionally analogous
to vertebrate nociceptors" [34]; "C. elegans avoids toxic chemicals by reversing its movement, and this
behavior is mediated by sensory neurons of the amphid, particularly, the ASH neurons" [34]. AWB detects a
repellent odour and ADL is among the neurons mediating avoidance of metal ions [34]. So the looming signal is
fed to the worm as if it were something to get away from. The read-out is the head motor neurons: "SMD motor
neurons help encode the steep amplitude of omega turns" and SMDD neurons "are required and sufficient for
head bending" [35]; RMD is included as the other head motor class named with SMD in the same study, a
statement we could verify only in an extracted full text, not an abstract. The backward command neurons
AVAL and AVAR (channels 41 and 46), which ASH synapses onto in this table and without which worms "were
unable to generate long reversals" [35], are recorded and not used to steer. **A caution that cannot be
designed away:** a worm lies on its side and bends its head dorsally and ventrally; it does not steer left
and right, and its left and right ASH neurons are not known to report the side of a stimulus. Mapping the
left half of the view to ASHL and reading left against right motor neurons is our convention. Anything the
worm arm does with left and right has to come from the small asymmetries of one animal's wiring or be learned.

**Culture: what is simulated.** Neurons at uniform random positions on an 8 by 8 sheet in units of electrode
spacing, the electrodes at the cell centres of cl-sdk's layout (channel = column x 8 + row) [11]. Each neuron
makes 60 connections, chosen with probability falling off as exp(−distance / 1 spacing). Excitatory weight
16 mV, inhibitory −50 mV. Short-term depression (each spike uses 40% of a sender's resource, recovering over
1.5 s), spike-frequency adaptation (+1 mV threshold per spike, decaying over 1.5 s) and background input
(each neuron gets a 50 mV event once a second on average) [38]. With these it is quiet between network-wide
bursts that come a second or two apart (11 in 20 s on network seed 0), which is what dissociated cortical
cultures do: "the network activity was dominated by population bursts", with intervals "between 1 and 300 s"
[38]. Not simulated: growth, maturation, cell types, extracellular voltage, stimulation artefacts, the
physical electrode spacing (cl-sdk does not state one), or anything else about a real dish. Pulse amplitude
is ignored. Channels 1, 2 and 3 are taken for control (below), so their electrodes are unused.

**Controls.**
- *Learning off* (`*_frozen`): the same brain, never changed.
- *Sides scrambled, learning on* (`fly_lateral_*`, `worm_lateral_*`): every connection keeps its sender, sign
  and strength and lands on its target or on the target's opposite-side partner with equal chance (fly: the
  first run's `fly_lateral` scramble, seed 1809; worm: the neuron whose name differs only in a final L or R,
  seed 1809 plus the replicate). Signals still travel. The first run's full shuffle went silent and is not
  used. The culture has no left and right in its wiring and gets no such control.
- *A random network the size of the worm's* (`generic_*`): 299 neurons, the worm's number of connections and
  its weights, senders and receivers drawn at random, the same share of inhibitory neurons, input and
  read-out pools of the worm's sizes on random neurons. This is the "small generic spiking network" of the
  task.

**Synapse strength for worm and generic.** One number each, set by one rule outside the game: the smallest
value in {1, 1.5, 2, 3, 4, 5, 6, 8} mV per synapse at which 500 ms of pulses on either side's input channels
makes both read-out pools fire (generic: on network seeds 0, 1 and 2). Worm: 2.0. Generic: 5.0.

### A3.2 Two ways of training

Both hear the same two events. **Good:** 35 game tics (one second) survived since the last event without
being hit. **Bad:** the player's health dropped (a fireball hit, including the fatal one).

1. **Reward-modulated plasticity** (`*_rstdp`), after Izhikevich [39]. Each plastic connection keeps an
   eligibility trace that grows by 0.05 x the sender's recent-spike trace (decaying over 20 ms) each time
   the receiver fires, so it marks connections whose sender fired just before their receiver. Eligibility
   decays over one second, as in the paper ("decays to c = 0 exponentially with the time constant τc = 1 s")
   [39], and saturates at 1 (about twenty such pairings). A good event sends one pulse on a reward channel;
   a bad event sends four pulses on a punishment channel (random play on pilot seeds gave about seven good
   events and 1.6 bad ones a game, so four makes the two roughly cancel). Each pulse changes every plastic
   weight by ±2% of the connection's ceiling x its eligibility: reward strengthens what recently drove a
   neuron to fire, punishment weakens it. Weights stay between zero and three times their starting value.
   **Departures from the paper:** (a) the depression half of spike-timing-dependent plasticity (receiver
   before sender) is left out of the eligibility; with it in, a unit test showed that an input pulsed faster
   than its target fires collects negative eligibility, so reward weakened the pathway that had just acted;
   (b) eligibility saturates; (c) after every reward or punishment pulse the plastic input to each neuron is
   rescaled to its starting total (synaptic scaling, as in the DishBrain mode below), so feedback moves
   weight between a neuron's inputs and cannot switch a whole network off or on. Without (b) and (c) the
   pilots' worm and generic networks, which are active everywhere at once, were silenced for good by their
   first hit. **The reward and punishment
   channels (1 and 2) exist only in this simulator** (a third, 3, tells the source to save its weights). A
   real culture has no such input, and the read-out says so wherever this mode's results appear.
2. **The DishBrain protocol** (`*_dish`), Kagan et al. [15]. No reward signal: the only feedback is
   stimulation of the sensory channels, and the connections change by plain spike-timing-dependent
   plasticity (both halves of the pairing rule applied directly, depression weighted 1.05, each pairing worth
   0.0001 x the trace x the ceiling; ceiling as above) with synaptic scaling once a second (the plastic input to each neuron is rescaled to its starting
   total). From the paper's methods: after a hit of the ball, a predictable stimulus "delivered at 75mV at
   100Hz over 100ms ... across all 8 stimulation electrodes simultaneously"; after a miss, an unpredictable
   one, "150 mV voltage and 5 Hz ... at random sites at a random timescale over the 8 predefined input
   electrodes, for a period of four seconds, followed by a configurable rest period of four seconds where
   stimulation is paused" [15]. Here: after a good event, 10 pulses at 100 Hz on all four sensory channels
   at once; after a bad event, four seconds in which each sensory channel independently gets a pulse with
   probability 5 Hz x one tic, then one second of nothing. **Departures from the paper:** the rest is one
   second, not four (the paper calls it "configurable"; shortened to save computing time); four sensory
   channels, not eight; the API takes current, so the two voltages are not reproduced and both stimuli use
   the game's 1 microamp pulse (the simulated brains ignore amplitude anyway); the paper does not give the
   random process, so independent pulses are our reading; the game is held still during both kinds of
   feedback, where in Pong the predictable stimulus "replaced other sensory information for the 100ms
   period" and the unpredictable one fell between rallies; the events are ours (a second survived, a hit),
   not a paddle hit and a miss; and the paper's cultures were about a million living cells on a 26,000-electrode
   array [15], which nothing here resembles.

### A3.3 Arms, training budget, seeds

| Arm | Brain | Wiring | Training | Replicates | Training games each |
|---|---|---|---|---:|---:|
| `fly_frozen` | fly | real | none | 1 | 0 |
| `fly_rstdp`, `fly_dish` | fly | real | reward / DishBrain | 1 | 30 |
| `fly_lateral_rstdp`, `fly_lateral_dish` | fly | sides scrambled | reward / DishBrain | 1 | 30 |
| `worm_frozen` | worm | real | none | 1 | 0 |
| `worm_rstdp`, `worm_dish` | worm | real | reward / DishBrain | 2 | 60 |
| `worm_lateral_rstdp`, `worm_lateral_dish` | worm | sides scrambled | reward / DishBrain | 2 | 60 |
| `generic_frozen` | random 299 | random | none | 2 | 0 |
| `generic_rstdp`, `generic_dish` | random 299 | random | reward / DishBrain | 2 | 60 |
| `culture_frozen` | culture | random on a sheet | none | 2 | 0 |
| `culture_rstdp`, `culture_dish` | culture | random on a sheet | reward / DishBrain | 2 | 60 |

- **Training games** are seeds 6001 upward for replicate 0 and 7001 upward for replicate 1. Seeds 1 to 50
  are never trained on, and neither are the seeds the pilots used. A replicate is a separate training run; for the generic
  network and the culture it is also a separately drawn network (network seed = replicate), and for the
  scrambled worm a separate scramble.
- **Sixty training games and two replicates; thirty games and one replicate for the fly.** The machine was
  heavily loaded by other work and the whole-brain model is far slower than the others (a pilot fly game took
  more than two minutes). Sixty games hold about 100 hits and 400 good events. These are small budgets and a
  limit of this run, stated in the read-out.
- **Scoring.** After its last training game each trained brain's weights are saved, and it plays the 50
  registered seeds **with learning off and no feedback**, so every scored game starts from the same brain and
  the seed-by-seed pairing with the first run holds. An arm's score on a seed is the mean over its replicates.
- **Learning-curve baseline** (`control` rows): for `*_rstdp` and `*_dish` of the fly, the worm (real wiring)
  and the culture, the same brain with learning off plays the same training games with the same feedback
  stimulation delivered. Not run for the sides-scrambled arms or the generic network, so those have no L1.
- **Check.** `fly_frozen` goes through the new engine and source. It should reproduce the first run's `fly`
  arm (269.4) seed for seed; the read-out reports how many of the 50 it does.

### A3.4 Hypotheses and decision rules

Outcome, seeds, pairing, bootstrap and the words "higher", "lower" and "no difference shown" are the first
run's (section 4). For each brain (fly, worm, culture) and each way of training:

- **L1, survival rises with training.** On the training games, take (trained brain − learning-off brain) on
  the same game. Statistic: the mean of that difference over the last third of training games minus its mean
  over the first third, replicates pooled; 95% interval from 10,000 bootstrap resamples of the games within
  each third. "Rises" if the whole interval is above zero. (DishBrain compared minutes 6 to 20 with minutes
  0 to 5 [15]; thirds are our equivalent.)
- **L2, trained beats learning-off.** Trained arm − `*_frozen` on the 50 seeds.
- **L3, the real wiring learns better than the same wiring rewired.** Trained arm − its sides-scrambled twin
  on the 50 seeds (fly and worm only).
- **L4, trained beats Cortical Labs' random source.** Trained arm − the first run's `cl_random` (256.5).
- **L5, against the reflex.** Trained arm − the first run's `reflex` (378.4). Reported as a distance, with the
  words "reaches the reflex" only if the interval is not wholly below zero.

What will be said:

- "**X learns to survive longer**" only if L1 and L2 both hold for the same brain and training mode. If only
  one holds, the read-out says which and does not call it learning.
- "**Its real wiring is why**" only if L3 also holds.
- "**It beats Cortical Labs' random source**" only if L4 holds, whatever L1 to L3 say.
- If a trained arm is *lower* than its learning-off twin, that is reported as training doing harm.
- If a brain's read-out is silent in the learning-off arm, reward-modulated learning has nothing to work on
  and the read-out says so.

Reported beside them, not as tests of the question: each `*_frozen` arm against `cl_random`; the trained worm
against the trained generic network (does a real worm's wiring do better than random wiring of the same
size); the generic network's own L2, L4 and L5; the share of tics spent stepping each way.

**No prediction is offered.** With about 1.6 hits a game the punishment signal is thin, the DishBrain
protocol's effect in a point-neuron model has no agreed mechanism, and the pilot (A3.5) showed no clear
trend in 20 games.

**Many tests.** Three brains by two modes by up to five rules is about 28 intervals, with no correction. One
or two stray "higher" or "lower" verdicts are expected by chance alone; this is why "learns" needs L1 and L2
together.

**After the primary arms are scored**, another model family reads the code and results adversarially, as on
the first run; what it finds is added as a further amendment and anything run because of it is labelled
exploratory.

### A3.5 What was seen before this was written

Nothing below used seeds 1 to 50.

- **Hits are rare and heavy.** Random play on seeds 2000 to 2029: 1.6 hits a game, most of them fatal or
  nearly (a hit took 21 to 168 of 100 health points). This set the size of the punishment and is why "bad"
  is a hit and not a death.
- **Probes outside the game** (500 ms of pulses to one side): the worm and generic strengths above; at 2.0 mV
  the worm's motor pools fire at nearly equal rates on both sides whichever side is stimulated (240 left
  and 258 right for the left input; 224 and 238 for the right), and the worm network, once stimulated, keeps
  itself active. At 5.0 mV the generic network lights up almost entirely.
- **The culture's parameters** were found by trying six settings and keeping the first that burst on its own
  (network seed 0, no game).
- **Engine identity.** The compiled engine reproduced the first run's engine exactly on the whole fly network
  over 1,500 steps of left-eye stimulation (13,503 spikes).
- **Pilot training**, never on seeds 1 to 50: up to 20 games an arm on seeds 2001 to 2020, 3001 to 3020 and
  4001 to 4020 (which is why the registered training seeds start at 6001), in four rounds while the rule was
  being fixed. Rounds 1 to 3 changed the rule, each change listed as a departure in A3.2: the depression half
  dropped from eligibility, eligibility bounded, scaling added. In the last round, with the registered rule
  (one replicate, 20 games, mean tics in the first ten games then the last ten): worm, reward 174 then 188;
  generic, reward 161 then 249; culture, reward 237 then 261; worm, DishBrain 245 then 365; culture,
  DishBrain 252 then 274; fly, reward 258 then 289 (its first ten games ran before scaling was added). The
  second ten games are different games from the first ten and there was no learning-off baseline, so these
  are not evidence of learning; they showed only that no network went silent and that weights moved (some
  worm and generic connections reached their floor or ceiling within 20 games). No pulse was lost between the
  game and the source in any pilot segment (the source counts what arrives).
- **Speed.** On the loaded machine a pilot game took about 17 s for the worm, 35 s for the culture and 69 s
  for the fly; the budget above was set to finish in an evening.

Not seen: any learning arm on seeds 1 to 50; any trained brain scored with learning off; any comparison in
A3.4.

### A3.6 What this cannot show, whatever the result

- **Nothing about living neurons, a CL1 or an organoid.** The "culture" is a few thousand point neurons with
  textbook plasticity. If it improves, that shows the protocol can move such a model, not that it moves
  cells; if it does not, that says nothing about Kagan et al.'s result.
- **Nothing about what a fly or a worm can learn.** The plasticity rule is generic, the same for every brain,
  and not taken from either animal; real flies and worms learn through specific circuits and modulators that
  are not modelled. The worm's neurons are not spiking neurons, and its left and right are not the game's.
- **Reward-modulated learning is not available on a CL1.** Its reward channel is a simulator convention.
- **Not that learning is impossible** if nothing learns: one rule, one set of constants chosen without
  search, 60 training games (30 for the fly), one scenario, one replicate for the fly.
- **Not the DishBrain protocol exactly** (departures listed in A3.2), and Doom's `take_cover` is not Pong.
- Scoring with learning off measures what training left in the weights. It does not measure play while
  feedback is being given, which is what the learning curve shows.

### A3.7 Records

Per-tic traces (action, looming energy by side, pulses, read-out spikes by side, player position and health,
fireball positions) are logged for every scored game of the new arms and for the first run's `reflex` and
`cl_random` replayed through the same loop; the full set stays in the local archive and seeds 1 to 3 of each
arm are committed under `findings/data/traces/` for replay. The worm wiring file's source, licence and hash
are in `sources.yaml`.

## Amendment 4, 4 December 2026: the harness was not exactly repeatable; fixed before any learning arm was scored

**Written after amendment 3 and before any learning arm has played a test seed.** It corrects a claim in
section 4 and changes plumbing only: no arm, seed, brain, learning rule, budget, hypothesis or decision
rule in amendment 3 is changed.

1. **The claim that was wrong.** Section 4 says "each fly-model episode is fully determined by its seed".
   The model, eye and decoder are, but the harness was not. Re-running first-run games while building the
   replay viewer gave `fly_lateral` seed 29 as 280, 280 and 278 tics against the first run's 279, and `fly`
   seed 26 with one more DNa02 spike and the same survival.
2. **The cause.** The first run opened a new `neurons.loop()` for every game and for every rest between
   games. cl-sdk starts a loop at whatever timestamp its producer process has reached, and the producer
   may or may not have finished the tick it was last asked for when the previous loop is left. So the
   second and later games of a session could start one tick earlier or later against the model's 0.2 ms
   steps (a tick is 699 samples, not a multiple of 5), and a pulse sent on a game's last tick could be
   handed over late. Reproduced with the worm model on pilot seeds
   2000 and 2001 (never test seeds): five runs of the same two-game session the old way agreed on the first
   game and split three against two on the second (48 pulses sent against 66).
3. **The fix.** A session now keeps one loop running from its first game to its last
   (`play.session_ticks`); rests are ticks of that loop with nothing sent. Inside a loop cl-sdk hands every
   pulse to the source before it asks for the tick the pulse belongs to. Both the first run's program
   (`play.run_cl`) and the learning runner use it.
4. **The proof.** With one loop, the same session run five times in five fresh processes gave identical
   rows each time, on a machine under heavy load from other work: the worm with learning off, three games
   (pilot seeds 2000 to 2002); `fly_lateral` seeds 28 and 29 in one session (138 and 280 tics every time;
   the first run recorded 138 and 279); the culture trained with reward for four games (seeds 2000 to 2003),
   where the saved weights were also byte-identical; and the worm trained by the DishBrain protocol for ten
   games (seeds 2000 to 2009), weights again byte-identical. A unit test plays a three-game toy session
   twice through the real simulator and requires identical rows. No learning arm played a test seed in
   these checks.
5. **What this means for the first run.** Its 450 episodes stand as recorded and are not rerun; its
   verdicts are not rescored. Their survival figures carry a tic or two of timing noise on some seeds that
   the read-out did not state. Amendment 3's check (`fly_frozen` against the first run's `fly`, seed for
   seed) now also measures that noise: the two are not expected to match on every seed, and the read-out
   reports how many do and how far the means differ. Comparisons against the first run's `cl_random` and
   `reflex` (L4, L5) use the first run's rows as registered; the re-logged copies are reported beside them.
6. **A learning run is now repeatable as a whole**: the same arm, replicate and seeds give the same rows
   and the same saved weights. Background input in the culture and the DishBrain protocol's random
   stimulation use fixed seeds.
7. **Replay logging, taken over from draft pull request #123.** `play.ViewLog` writes, for chosen seeds, the
   screen and one record per tic (action, looming energy, pulses, spikes per channel, health, positions of
   the player and every object), and both sources can append every spike of every neuron to a file. It is
   switched on by environment variables and a unit test checks it changes no spike. This is the format the
   dive's replay viewer reads. A session also now kills its simulator process when it ends, because cl-sdk
   could leave one spinning. In this run it is on for seeds 25 and 29 (the viewer's two games) of every
   scored arm; the compact traces of A3.7 are logged for every scored game as registered.

## Amendment 5, 4 December 2026: after the learning arms were scored, and after an adversarial review

**Written after every arm in amendment 3 had been scored.** The registered arms, seeds, rules and verdicts
are unchanged and are reported as registered in the read-out. This amendment records how the run went,
corrects statements in amendments 3 and 4 that the run or the review showed to be wrong, and lists what was
added afterwards. Everything added is labelled exploratory.

**How the run went.**

1. Every arm in A3.3 was trained and scored with the registered budget: 1,080 training games, 540 baseline
   games (`control`), 1,300 scored games, and 100 replayed games of the first run's `reflex` and
   `cl_random`. No pulse was lost in any training segment.
2. The run was stopped once, part-way through training, when the session running it ended, and was resumed
   from the weights saved after each ten games (amendment 4 shows that gives the same rows). The stopped
   session had begun scoring `fly_frozen`; nothing from that was recorded or looked at, and those games
   were played again. Phases then ran side by side into separate files, which `analyse_learning.collect`
   gathers into `episodes_learning.jsonl` (it refuses two differing copies of one game).
3. `fly_frozen` goes through the new source; the first run's `fly` arm is the comparison. `reflex` replayed
   identically on 50 of 50 seeds.

**Statements in amendments 3 and 4 that were wrong.**

4. A3.2 said synaptic scaling means feedback "cannot switch a whole network off or on". It can and did.
   Under reward training both worm replicates, both sides-scrambled worm replicates and one generic
   replicate lost their read-out for good within 7, 4 and 20 training games. Scaling holds each neuron's
   total plastic input; it does not stop that input moving off the sensory connections. A3.5 reported that
   no network went silent in the pilots (20 games, other seeds); the registered run did not repeat that.
5. A3.2 said the plastic input to each neuron "is rescaled to its starting total". The code
   (`engine.normalise`) rescales and then clips each connection at its ceiling without handing the clipped
   part to the neuron's other inputs, and leaves a neuron whose plastic inputs are all zero at zero. So
   totals fall short where a connection is at its ceiling (the review found a worm neuron at 130 mV against
   a starting 138). The code is left as it ran.
6. A4.5 said the first run's figures carry "a tic or two of timing noise on some seeds". On single games it
   is far more: `fly_frozen` matches the first run's `fly` exactly on 28 of 50 seeds and within two tics on
   35; the other 15 differ by 9 to 252 tics (seed 27: 253 then 505; seed 20: 338 then 115). The means agree
   (269.4 and 268.0). A step landing a tic earlier or later can decide whether a fireball hits, and the new
   sessions also add a two-second warm-up, so the two causes are not separated.
7. A3.3 said every scored game "starts from the same brain". It starts from the same connections. Scored
   games were played ten to a simulator session with 20 quiet tics between them, and the neurons' running
   state (voltages, adaptation, the culture's background input) carries from one game to the next.
8. A3.4 counted "about 28 intervals". The read-out reports 40, counting the comparisons listed there as
   "reported beside".
9. Three approximations in the code that A3.2 does not state: eligibility is decayed once per stretch of
   simulation (at most one game tic, 28 ms, against its one-second decay) and not step by step; scaling in
   the DishBrain mode happens when a stretch crosses a one-second boundary and not exactly on it; and the
   predictable stimulus holds the game for four tics, 112 ms, not 100 ms.

**The adversarial review.** After the registered arms were scored, a reviewer from another model family
(OpenAI's Codex command-line agent, read-only, told to break the inference) read the pre-registration, the
code and the results. Its text is kept with the run's records, not in git. It found no error in the scoring
arithmetic, no wrong weights loaded at scoring, no duplicate or missing game, and no lost pulse. What it did
find, and what was done:

| Review finding | What was done |
|---|---|
| Scaling is not exact and cannot prevent silence | Confirmed in the code; items 4 and 5 above |
| The learning-off baseline for L1 is not like-for-like: it ran in sessions of 20 games where training ran in sessions of 10, and its DishBrain random stimulation used a different random stream | Confirmed. A matched baseline was run (below). The registered L1 verdicts stand as registered and are read with this caveat |
| Scored games share neural state inside a session, so resampling single games overstates certainty | Confirmed; item 7. L2 is also reported resampling whole sessions (below) |
| Every "beats the random source" claim depends on which draw of that source is used, including the first run's | Confirmed; extra draws below. The replay also differs from the first run in harness timing, so the gap between 256.5 and the later draws is not purely sampling |
| Amendment 4 understated the first run's repeatability problem | Confirmed; item 6 |
| L3 compares trained end-points, not learning gains; the plastic sets differ (1,654 and 1,623 connections); worm against generic differs in more than wiring (2 and 5 mV per synapse, random input and read-out neurons) | Accepted. The read-out says L3 shows the trained fly kept the untrained fly's lead and nothing more |
| A step command is not movement: brains pin themselves to a wall | Confirmed from the traces (below) |
| The reward-trained worm lost its read-out; whether the whole network is silent was not shown | Checked in the full spike log of one scored session of each replicate (ten games): only the six stimulated sensory neurons and one other neuron (ADFL) fired at all |
| The approximations in item 9 | Stated; not changed |
| Better play during DishBrain training could be the stimulation acting on the network, not learning | A carry-over check was run (below) |
| The read-out must say "not shown to learn", not "cannot learn" | Done |

**Exploratory additions.** None is a registered test and none changes a registered verdict.

- **More draws of Cortical Labs' random source.** Four more replays of `cl_random` on the 50 seeds, each
  with its own random stream (`learn --phase relog --relog-draws 5`), run after the first replay scored
  202.3 against the first run's 256.5 and while the last fly arm was still being scored; they use no
  learning arm. The read-out compares arms with the per-seed mean of all six draws.
- **The training gap**: trained minus learning-off over every training game, where L1 is its change.
- **Input strength left**: for each trained brain, the summed strength of the plastic connections leaving
  the stimulated neurons, against its starting value.
- **A matched baseline** (`learn --phase matched`): the learning-off brain on the training games in
  training's own ten-game sessions with training's feedback random stream.
- **Carry-over** (`learn --phase carry`): the brain as training left it, learning off, on the training
  games with feedback on, in the same sessions.
- **L2 resampling sessions**: the same differences, with the five ten-game scoring sessions resampled
  instead of the 50 games.
- **Movement**: from every scored game's trace, the share of tics on which a step was commanded and the
  share of those steps that moved the player nowhere.

**Not done.** No arm was rerun with exact scaling, with step-by-step eligibility decay or with the brain
reset between scored games. The sides-scrambled arms and the generic network still have no learning-off
baseline. The carry-over check was run for the DishBrain worm only. The exploratory phases add 660 games
(540 matched, 120 carry-over) to the 3,220 registered or replayed.

Asked for by Pat. On the game, 2 December 2026: "Or doom. Not a home made game. But if
descent is doable maybe?" On the hardware: no CL1, no paid cloud and no account in this run; those come
back to Pat as a question with the cost.

Numbers in square brackets point to the source list at the end; `sources.yaml` holds each source's
licence, the quote it rests on and the hash of each file used.

## Amendment 6, 8 December 2026: two rules of the model corrected to the published ones; the first run's arms rerun

**Written after every earlier run was scored, and before any episode of the corrected model on a test
seed.** It is committed and pushed before the rerun starts, so the order can be checked from the history.
Pat, 8 December 2026, asked whether to fix and rerun or to declare the difference and keep the runs:
"Rerun".

1. **What was wrong.** Section 2 says "Shiu et al.'s equations and parameters unchanged". Two rules were
   not the published ones. Neither was intended; both are in every run before this amendment (the first
   run's 450 episodes, the probe, and every learning arm of amendment 3).
   - *Input that arrives while a neuron is refractory.* The published model declares
     `dg/dt = -g / tau : volt (unless refractory)` [5, `model.py` line 46]. Brian2's guide, on variables
     with that flag: "a variable of a neuron that is in its refractory period is read-only: incoming
     synapses or other code will have no effect on the value of v until it leaves its refractory
     period" [40] (v is that page's example; in the published model g carries the flag too). Our two engines (`fly_doom/lif.py` and `spiking/engine.py`) added that input to g,
     where it acted once the refractory period ended. The delay is 1.8 ms and the refractory period
     2.2 ms, so this is the ordinary case for two connected neurons that fire together. Found by Codex
     (gpt-6-astra) reading pull request #121 on 8 December 2026; reproduced: two neurons that fire
     together, one exciting the other with 250 synapses, gave a second spike at 8.0 ms that the published
     rule does not give. The comment in `lif.py` that said "as in Brian2" was wrong.
   - *Where an input event lands.* The published model gives input neurons a `PoissonInput` with
     `target_var='v'` [5, `model.py` lines 85 to 98]. Ours added the event to g. This one was found in
     the first run's review and is declared in `lif.py` and amendment 2's exploratory probe; it was not
     corrected then.
2. **The correction.** Both engines now discard synaptic input to a refractory neuron and put an input
   event on v. The learning engine's background events (ours, for the simulated culture; not part of the
   published model) follow the same rule. `lif.RUN1` holds the two earlier rules and `FLY_MODEL=run1`
   selects them, so every earlier run can still be reproduced; unit tests pin both behaviours in both
   engines. Nothing else in the model, the eye, the channel map, the decoder or the game is changed.
3. **What is rerun.** The first run's nine arms (`random`, `still`, `reflex`, `cl_random`, `fly`,
   `fly_steer4`, `fly_mirror`, `fly_shuffled`, `fly_lateral`) on the 50 registered seeds, 1 to 50, with
   `python -m dives.fly_doom.play`, ten games to a session as before. Rows go to
   `findings/data/episodes_published.jsonl`, the summary to `findings/data/summary_published.json`, the
   charts to `findings/charts/published/`. The probe of section 3 is rerun to
   `findings/data/probe_published.json`. The first run's files are not touched and its verdicts stand as
   recorded, as verdicts on the earlier rules.
4. **Hypotheses and decision rules.** H1, H2 and H3 of section 4, with their statistic, interval and
   verdict words, unchanged, scored on the rerun's rows by the same `analyse.py`. `fly_lateral` and the
   comparisons amendment 2 added stay exploratory. One comparison is added, exploratory: each arm's
   rerun against the same arm of the first run, seed by seed. No arm, seed, threshold or exclusion is
   changed, and none will be after the rerun is looked at.
5. **What else differs from the first run, besides the two rules.** The rerun plays through the one-loop
   session of amendment 4, which the first run did not have, and on a different machine (Linux, 20
   threads; the first run was on a Mac under load) from the same `uv.lock`. Amendment 5 measured the
   harness alone: the earlier rules through the new loop (`fly_frozen`) gave a mean of 268.0 against the
   first run's 269.4, with single seeds moving by up to 252 tics. So a difference between the rerun and
   the first run on one seed is not evidence about the rules; the arm means and the paired intervals are
   what is read. The arms without the fly model (`random`, `still`, `reflex`, `cl_random`) are rerun so
   that every comparison is within one harness; the two rules cannot change them.
6. **What was seen before this was written.** The unit tests. Two pilot games of `fly` on pilot seeds
   2000 and 2001 (never test seeds), to time the run on this machine: 405 and 119 tics under the published
   rules, 403 and 119 under the earlier ones; the published pair, played again in a fresh process, gave
   identical rows. No game on seeds 1 to 50 has been played with the corrected model.
7. **What is not rerun here.** The learning arms of amendment 3. Their engine carries the correction,
   but the constants of the worm, the culture and the generic network (A3.1) were set under the earlier
   rules, and their training is long. They are redone, with their own registration, in the Pong
   reproduction and the full Doom training run. Until then the learning
   results in the read-out are results of the earlier rules and the read-out says so.
8. **Not checked.** The same review showed, on a three-neuron loop, that the quiet tics between games do
   not prove the network is back at rest. Whether the real connectome is still active after them was
   not measured; amendment 5 (item 7) already states that running state carries from one game to the
   next within a session.
9. **What this cannot show.** Everything in section 5 and A3.6 still holds. The corrected model is the
   published one in its equations; it is still numpy at a 0.2 ms step with scheduled pulses, not a
   Brian2 run with Poisson input.

## Amendment 7, 8 December 2026: after the rerun, and after a review of the read-out

**Written after amendment 6's rerun was scored.** Nothing registered is changed: no arm, seed, rule or
verdict, and no figure computed from committed episode rows. It records how the rerun went and corrects
statements that Codex (gpt-6-astra) disproved when it read the whole stack on 5 December 2026 (its comment
is on pull request #125) and pull request #122 on 8 December.

1. **How the rerun went.** 450 episodes in about 17 minutes, eight workers, no failed session. Committed
   after the registration (amendment 6, commit 07371c9, pushed before the run started). H1, H2 and H3 give
   the same verdicts as the first run with smaller margins; the read-out's "Third run" section has the
   figures. The machine alone moved the software reflex on 4 of 50 seeds, so the rerun does not isolate
   what the two corrected rules did.
2. **"Blocked by a wall" was not measured.** The read-out's table of steps that "moved nothing" counted tics
   on which the player's position, rounded to a whole map unit in the trace, did not change. That also
   happens away from any wall. The read-out and `analyse_learning.movement` now say what was counted; the
   stored figure is renamed `share_of_steps_rounded_position_unchanged` and its values are unchanged. The
   row for this finding in amendment 5's table ("brains pin themselves to a wall ... Confirmed from the
   traces") claimed more than the traces show.
3. **The scaling step did not keep a neuron's total input constant.** The read-out said it had, and
   explained the silent networks by redistribution alone. Amendment 5 (item 5) already recorded that
   `engine.normalise` drops what it clips. The read-out now says so and says the two causes were not
   separated. The code is left as it ran.
4. **"One lucky draw" was not shown.** The first run's random-source score (256.5) and the later draws
   (202 to 241) were played through different loops, and one later draw reuses the first run's seeds. The
   read-out now says the gap is not explained. The rerun played the source twice more through the continuous
   loop: 226.4 and 209.8.
5. **Amendment 1's timing cannot be checked from the history.** Amendment 1, the code it describes and all
   450 first-run rows first appear together in one commit (6f97e8f, 4 December, 14:32 +1100). Its statement
   that the changes were made before any test-seed episode with neurons is an account written afterwards,
   not something the history proves. The original registration (c0e4b3b, 12:35) does precede it.
6. **A fault in the learning engine, fixed; a replay did not meet it.** A connection of exactly zero
   strength, or inputs that cancel exactly, could enter a target twice in the engine's per-step list, which
   holds one entry per neuron and was not bounds-checked (`engine._run`). A step that pushed more entries
   than there are neurons would have written past the list. Fixed with a mark of its own, with tests that
   failed first. Learning does produce zero-strength connections (12% of the fly's changeable ones after
   reward training), so the question was whether any committed run met it. The saved connection strengths
   are not in git and were not on the machine where this was fixed, so every game of the second run that used
   the spiking engine was replayed there: its training (1,080 games), its scored games (1,300: the registered
   test arms) and the exploratory games added after its review (540 time-matched controls, 540 matched
   baselines and 120 carry-over games), on the earlier rules
   (`FLY_MODEL=run1`), with the engine counting what the old list would have been asked to hold on every
   step. It never reached the list's size: at most 87% of it for the simulated culture (3,487 of 4,000),
   71% for the random network (211 of 299), 50% for the worm (149 of 299) and 13% for the fly (18,462 of
   138,639). `findings/data/old_list_pushes_replay.json` has every network. What this shows and does not:
   it is a replay on another machine, whose scores differ from the committed ones by a few tics on some
   arms (the reward-trained culture's time-matched control by 15, the fly trained by the DishBrain protocol
   by 12; most by under 4), not the committed run itself. The 300 re-logged games of the random source and
   the reflex use no spiking network, so there was nothing of theirs to replay. So no overflow was met in a
   like-for-like replay of every engine game, with room to spare, and none is proven absent from the
   original run.
7. **The decoder does not wait for its window to fill.** The first run's read-out said the fly model was
   late partly because the four-tic window had to fill. It acts on the first tic the window holds more
   spikes on one side. Corrected in the read-out; no figure depends on it.
8. **The rerun is played a second time, because the corrected rule had a hole.** Written before the second
   playing. Codex's read of pull request #128 (8 December) found that a source skips its network forward
   while it is "at rest", that "at rest" did not look at refractory periods, and that skipping does not run
   them down. A neuron that fired just before a quiet stretch stayed refractory through it and, under the
   corrected rule, discarded the first input after it. Under the earlier rules the same shortcut only
   delayed that input. Fixed: a network with a refractory neuron is not at rest; and direct stimulation no
   longer reaches a refractory neuron either (the published v and g are both read-only then; the scored
   games stimulate only input neurons, which have no refractory period). The 450 rows of the first playing
   are kept as `findings/data/episodes_published_before_idle_fix.jsonl` with their summary, and are not
   used for any verdict. The second playing uses the same arms, seeds, rules and commands as amendment 6 and
   replaces `episodes_published.jsonl`; the read-out reports how many games changed. Seen before this was
   written: the first playing's figures (the read-out as committed at 7c9d785).
   **How the second playing went** (written after it): every row of the eight arms other than Cortical
   Labs' random source is identical to the first playing's, so the hole did not touch this run. The random
   source, a new stream each time, gave 209.8 against 226.4, which moves the two comparisons that use it;
   the read-out gives both.

## Amendment 8, 9 December 2026: a third learning pass, registered before any of its games on a test seed

**Written before any game of this pass on seeds 1 to 50, and committed and pushed before its training
starts.** Pat, 5 December 2026, on the second run's null: "Let fly doom run to completion".
The second run (amendment 3) found nothing that learned, and its review (amendment 5) found
three faults in how it trained. This pass trains again with those three fixed, a reward rule that no
longer punishes the pathway carrying the warning, a larger budget, and the corrected model rules of
amendment 6. It is one pass: there will be no further change to a rule after this is pushed, whatever it
shows.

### A8.1 What is changed from amendment 3, and nothing else

1. **The model rules are the published ones** (amendment 6). Amendment 3's arms ran on the earlier rules.
   The constants of the worm, the generic network and the culture (A3.1) were set under the earlier rules
   and are not retuned; A8.4 says what the pilots showed of them.
2. **Synaptic scaling is exact** (`Plasticity.exact_scaling`, written for the Pong reproduction): what a
   connection loses at its ceiling is handed to the neuron's other plastic inputs, so a neuron's total
   plastic input returns to its starting value unless every input is at its ceiling. Amendment 5, item 5.
3. **Punishment spares the connections that leave a stimulated neuron** (`rstdp_spare`,
   `Network.spare`). In the second run a hit sent four punishment pulses that weakened every connection
   that had just driven its receiver, and at the moment of a hit that is the path from the looming
   detectors inward. Reward-trained worms lost their read-out within a few games (amendment 5, item 4).
   Now punishment changes only plastic connections whose sender is not one of the neurons the game
   stimulates; reward still reaches every plastic connection. Everything else about the reward rule is
   A3.2's: the eligibility trace and its constants, one reward pulse for a good event, four punishment
   pulses for a bad one, 2% of the ceiling a pulse, scaling after every pulse.

   | Brain | Plastic connections | Spared from punishment | Still punishable |
   |---|---:|---:|---:|
   | Fly | 1,654 | 1,526 | 128 |
   | Fly, sides scrambled | 1,623 | 1,499 | 124 |
   | Worm (and sides scrambled) | 2,190 | 70 | 2,120 |
   | Generic network (seeds 0, 1) | 3,079, 3,078 | 51, 74 | 3,028, 3,004 |
   | Culture (seeds 0, 1) | 153,363, 153,969 | 5,602, 4,607 | 147,761, 149,362 |

   The fly's plastic set is the paths of at most two steps from the looming detectors to DNa02, so most
   of it leaves a stimulated neuron: for the fly, punishment now acts on the last step onto the steering
   neuron only. That is a property of this rule on this plastic set, stated before the run.
4. **The DishBrain way of training** is A3.2's with exact scaling (`stdp_exact`) and nothing else changed.
5. **Budget.** Sixteen times amendment 3's: 480 training games for each fly arm (was 30) and 960 for each
   replicate of every other arm (was 60), two replicates as before, one for the fly. Training seeds as
   A3.3 (6001 upward for replicate 0, 7001 upward for replicate 1).
6. **A learning-off baseline in the same sessions as training, for every trained arm.** The `matched`
   phase of amendment 5: the same brain with learning off plays the same training games in the same
   sessions with the same feedback and the same feedback random stream. It is the baseline for L1 here,
   and the sides-scrambled arms and the generic network now have one.
7. **More than one draw of the random yardstick.** Cortical Labs' random source is replayed five times
   on the 50 seeds through this pass's loop, each with its own stream; L4 is scored against the per-seed
   mean of the five.
8. **Sessions.** The fly saves its connections every 5 training games (was 10), so that a stopped job
   loses at most about a quarter of an hour; a fly training session is therefore 5 games. Other brains
   save every 10. Scored games are played ten to a session as before, and running state carries between
   games within a session (amendment 5, item 7).

### A8.2 Arms

| Arm | Brain | Wiring | Training | Replicates | Training games each |
|---|---|---|---|---:|---:|
| `fly_frozen` | fly | real | none | 1 | 0 |
| `fly_reward3`, `fly_dish3` | fly | real | reward (sparing) / DishBrain | 1 | 480 |
| `fly_lateral_reward3`, `fly_lateral_dish3` | fly | sides scrambled | reward (sparing) / DishBrain | 1 | 480 |
| `worm_frozen` | worm | real | none | 1 | 0 |
| `worm_reward3`, `worm_dish3` | worm | real | reward (sparing) / DishBrain | 2 | 960 |
| `worm_lateral_reward3`, `worm_lateral_dish3` | worm | sides scrambled | reward (sparing) / DishBrain | 2 | 960 |
| `generic_frozen` | random 299 | random | none | 2 | 0 |
| `generic_reward3`, `generic_dish3` | random 299 | random | reward (sparing) / DishBrain | 2 | 960 |
| `culture_frozen` | culture | random on a sheet | none | 2 | 0 |
| `culture_reward3`, `culture_dish3` | culture | random on a sheet | reward (sparing) / DishBrain | 2 | 960 |

The `*_frozen` arms are amendment 3's definitions, played again in this pass so that every comparison is
on the published rules and within one harness. `reflex` is replayed once and `cl_random` five times.

### A8.3 Hypotheses and decision rules

A3.4's, unchanged: the outcome (tics survived on seeds 1 to 50, learning off, no feedback), the pairing by
seed, the 10,000-resample bootstrap and its 95% interval, the words "higher", "lower" and "no difference
shown", and L1 to L5 with what may be said for each. Three things in them are fixed by A8.1 and stated
here so that nothing is chosen later:

- **L1** uses the `matched` baseline: (trained - matched) on the same training game, last third of the
  training games minus first third, replicates pooled.
- **L2** is against this pass's `*_frozen` arm; **L3** against this pass's sides-scrambled twin.
- **L4** is against the per-seed mean of this pass's five `cl_random` draws; **L5** against this pass's
  `reflex`.

"**X learns to survive longer**" still needs L1 and L2 together for the same brain and way of training.
Reported beside the tests, as in amendment 5 and not as tests: L2 with the five ten-game scoring sessions
resampled instead of the 50 games; the summed strength left on the connections out of the stimulated
neurons; whether any trained brain's read-out is silent on the scored games; each `*_frozen` arm against
the random source; the trained worm against the trained generic network. Three brains by two ways of
training by five rules is up to 28 intervals with no correction, as before.

**No prediction is offered**, except this: the second run found nothing, the Pong reproduction's pilots
show the same networks barely change their play under these rules, and a null here would be the third.

### A8.4 What was seen before this was written

Nothing below used seeds 1 to 50 with a brain of this pass.

- Everything in amendments 3 to 7 and the second and third runs' read-outs.
- The unit tests of the two engine changes.
- The Pong reproduction's pilots and registration (`dives/2026-dishbrain-pong/README.md`, section 6),
  which use the same networks and the exact-scaling rules in another game.
- **Pilots**, training games on seeds 9001 upward (not used before in this dive; never scored), one
  replicate, on a machine busy with the Pong sessions: 5 games for each of `fly_reward3` and `fly_dish3`,
  20 for each of the worm, generic and culture arms with real wiring.
  - *Time a game:* fly 30 s under reward and 150 s under the DishBrain protocol (its four seconds of
    random stimulation after a hit are slow to simulate); worm about 1 s; generic about 1 s; culture 3 s
    and 5 s. The budget in A8.1 was set from these: the fly's DishBrain arms are most of the run.
  - *No pulse was lost* in any pilot session.
  - *Scaling held.* After reward training every neuron's summed plastic input equalled its start exactly.
    Under the DishBrain protocol, where scaling is once a second and the save falls between two of them,
    the largest gap was 0.46 mV (worm).
  - *The input pathway was not worn away.* Summed strength on the connections out of the stimulated
    neurons, against the start: worm 1.61 and generic 2.84 under reward (they grew), culture 1.36; under
    DishBrain worm 1.05, culture 0.98; fly 1.00 under both after its 5 games.
  - *The worm's read-out is thin on the published rules, and thinner after reward training.* Its motor
    pools gave about 55 spikes a game in the first ten pilot games under reward and 26 in the second ten
    (85 and 90 under DishBrain), and it stepped on about one tic in ten to twenty. It is not silent; whether it
    goes silent over 960 games is something the run will show. Nothing was retuned.
  - *Mean tics survived, first ten pilot games then second ten* (different games, no baseline, so not
    evidence of anything): worm 184 then 170 under reward, 189 then 193 under DishBrain; generic 187 then
    215, 258 then 209; culture 255 then 264, 244 then 278; fly 235 and 250 over its five.
  - *The matched baseline was tried on two of them*, to check the phase runs: the generic network with
    learning off scored 235 then 241 on the games where reward training scored 187 then 215, and the
    worm with learning off 207 then 174 where DishBrain training scored 189 then 193. Twenty games; the
    first is in the direction of training doing harm.
- Not seen: any game of this pass on seeds 1 to 50; any trained brain of this pass with learning off; any
  comparison in A8.3.

### A8.5 How it is run

One job, `python -m dives.fly_doom.train_job`: train every arm, play the matched baselines, score the 50
seeds, replay the two yardsticks, then stop. Each step skips what is already on file and training resumes
from its last save. It runs as the user service `fly-train-doom` (the Linux counterpart of the launchd job
the task names), niced to 10, two simulator sessions at a time (each is two busy processes), from a
checkout of this branch pinned at the registered commit in `train/doom`, writing rows and weights to
`train/doom-data` and its log to `logs/fly-train-doom.log`. Nothing is scored by hand: the
job plays the scored games itself after training ends, and the rows are scored by
`dives.fly_doom.analyse_pass3`, which was written and tested before the run and refuses a pass that is
short of its registered budget. An adversarial read by another model family follows the scoring, as
before. From the pilots the whole job is about two and a half days.

### A8.6 What this cannot show, whatever the result

A3.6, all of it. And: a pass registered after two nulls and a review is a harder test of the rule than of
the brains; if something learns here it is one result under one rule chosen with hindsight about the
second run, and it would need repeating on fresh seeds before it meant much.

### A8.7 Restarted once, before any scored game (9 December 2026, 10:05)

The job was started at 09:44 from the commit that registered this amendment and stopped at 10:05, after
40 training games (35 of `fly_reward3`, 5 of `fly_dish3`) and no scored game, when a read by another model
family (Codex) found faults in how it would run. Those rows and saves are set aside
(`train/doom-data-stopped-0944`) and are in no result. The job then started again from nothing.
What changed, and nothing else:

1. **The fly's two DishBrain-protocol arms save every 3 games, not 5** (corrects A8.1 item 8). Their
   first 5 games took 948 seconds on a busy machine, over the quarter of an hour the job is allowed to
   lose. A session for those two arms is therefore 3 games, 160 sessions in all; their matched baseline
   follows. Every other arm is as registered. This is a change to the registered schedule, made after
   seeing only how long five training games took.
2. **A correction to A8.1 item 2, not a change to the rule.** Scaling multiplies, so a connection that
   has fallen to zero stays at zero and takes no share of what the others hand on. A neuron's total
   plastic input therefore returns to its starting value unless every input that is above zero is at its
   ceiling, not "unless every input is at its ceiling" as written. The code is as registered; the
   read-out will report how much of each brain's plastic input was left at the end and how many
   connections ended at zero.
3. **Stopping and starting.** On starting, training rows past an arm's last save are removed, because
   those games are played again from that save; a save left behind by a stopped session is deleted
   before the session that replaces it; and a session's rows are written in one piece. Before this a
   stop in the middle of a write could have left a game on file twice, which the scoring refuses.
4. **Scoring checks which games it has, not how many**: the training and baseline games must be exactly
   the registered replicates and seeds, and the scored games exactly seeds 1 to 50 for every replicate
   and draw. The decision rules in A8.3 are unchanged.

Codex also showed that several of this pass's tests would have passed with the thing they claim removed;
tests were added for a rise that beats nothing, a missing baseline, the mean of five draws against one,
the right number of the wrong games, a chain of saves, and sparing by sender.

## Amendment 9, 10 December 2026: the third learning pass as it ran

**Written after the pass was scored.** Nothing in amendment 8 is changed by this; it records what
happened. The results are in the read-out's "Fourth run" section.

1. **The job finished and was scored once.** It ended itself on 10 December at 18:46 with 36,160 games on
   file. `dives.fly_doom.analyse_pass3` accepted the file as exactly the registered games and was run once.
   The file's SHA-256 before compression is
   `c35084b785e84b5477966319d1d447d819ecd030b463c460f7f95995c4e58b07`.
2. **One departure from A8.5.** On 10 December at 07:43 the job was stopped and restarted with five
   simulator sessions at a time instead of two, to finish sooner. 16,600 training games were on file; the
   culture's DishBrain training was in progress and resumed from its last saves. No scored game of any
   arm had been played; every learning-off twin's game and every scored game was played after the
   restart. No rule, seed, arm, budget or line of code changed. Amendment 4 (items 4 and 6) showed that a
   session gives the same rows and saved weights whatever the load on the machine, so this should change
   nothing; it was not re-proved for this run.
3. **Added after scoring, and exploratory:** `dives.fly_doom.pass3_beside` (each replicate's score and each trained brain's comparisons taken alone, how
   often each brain stepped, how often it stepped away from or toward a warning, and the connection
   strengths A8.7 item 2 promised). None of it is a test.
4. **The review A8.5 promised is owed.** The adversarial read by another model family could not be done
   on the day (Codex was unavailable until 15 December). A fresh Claude reviewer, told to break the
   inference, read the scoring and the first draft of the write-up. It confirmed the registered figures
   and found the draft's explanations wrong, chiefly in three places: the culture's pooled pass is carried by
   neither replicate alone; the worm's L3 rests on one of its two scrambled twins; and the draft measured
   "aim" one way for the worm and another for the fly. The read-out is as corrected. The cross-family
   read is still to come and its findings will be a further amendment.

## 1. What is openly available

### The fly connectome

| Fact | Value | Source |
|---|---|---|
| Neurons in the reconstruction | 139,255 | [1] |
| Synapses between them | 54.5 million | [1] |
| Release used by the papers and here | version 783 | [1] |
| Cell types named | 8,453 | [2] |
| Licence of the papers and their supplementary data | CC BY 4.0 | [1] [2] |
| Connection tables on Zenodo (record 10676866), no login | CC BY 4.0 | [3] |
| FlyWire's own download page (Codex) | needs a Google sign-in, so not used | [4] |

What this dive uses: the connection table packaged with the Shiu model [5] (MIT licence; 138,639 neurons,
15,091,983 connected pairs, 54,492,922 synapses, counted from the file on 4 December 2026) and the
neuron annotation table published as Supplementary Data 1 of Schlegel et al. [2] (139,255 rows; cell type
and side for each neuron). The annotation table's maintained copy on GitHub has no licence file, so the
copy published with the CC BY paper is the one used.

### Existing simulations of it

- **Shiu et al. 2024** [5] [6]: a leaky integrate-and-fire model of the whole brain, every neuron identical,
  each connection weighted by its synapse count and signed by its predicted transmitter, one free
  parameter. The paper tests it on feeding initiation and antennal grooming and reports that 91% of 164
  predictions it could test agreed with experiment. Its stated limits: no neuron shape, no receptor
  dynamics, no gap junctions, no non-spiking neurons, no internal state, no neuropeptides, and zero resting
  firing, so inhibition of a silent neuron does nothing. The code and connection table are public (MIT).
  **This is the model used here.**
- **Lappalainen et al. 2024** [7]: a model of the fly's visual system whose unknown parameters are trained
  on an optic-flow task. It is built on older, smaller connectomes (FIB-25 and FIB-19), not FlyWire. Code
  is MIT. Not used here; it is the natural replacement for this dive's software eye (section 6).
- **Eon Systems, March 2026** [8]: the Shiu model driving a simulated fly body, described by the company
  as "the first embodied fly upload". The company's own caveats: the behaviours "lean heavily on the body
  model's existing controllers", many brain-to-body mappings "were chosen by hand", and vision does not
  substantially influence the output. Critics made the same point more sharply [9]. This dive has the
  same weakness in one place and says so: the eye is software and the steering read-out is chosen by hand
  from the literature.

### Cortical Labs' API and simulator

| Fact | Value | Source |
|---|---|---|
| Entry point and loop | `cl.open()`; `neurons.loop(ticks_per_second=...)`, up to 25,000 a second | [10] |
| What a tick gives | detected spikes (`tick.analysis.spikes`: channel, timestamp, 75 samples in microvolts) and the stims delivered | [10] |
| Stimulation | `neurons.stim(channels, StimDesign, BurstDesign)`; pulse widths in multiples of 20 microseconds, current at most 3.0 microamps, charge at most 3.0 nanocoulombs, at most 200 Hz on a channel | [10] |
| Channels | 64 in an 8 by 8 array; 0, 7, 56 and 63 cannot be stimulated and 4 is the reference, leaving 59 | [11] |
| Recording | `neurons.record()` to HDF5; named data streams | [10] |
| Simulator | `cl-sdk` 1.0.0 (11 June 2026), `pip install cl-sdk`, Python 3.12 or later, no account or key | [11] |
| Simulator licence | CC BY-NC 4.0: non-commercial | [11] |
| What the built-in simulator does | replays a recording you supply, or generates random spikes; Cortical Labs: it "generates non-learning control data that does not respond to stimulation" and "must not be relied upon for experimental purposes" | [10] |
| Custom sources | since 1.0.0 a program can register its own source of activity, which receives every stimulation pulse (`cl.sim.set_simulator_data_source`, `on_stim`) | [11] |
| Accelerated time | `CL_SDK_ACCELERATED_TIME=1` runs the clock as fast as the code allows | [11] |
| CL1 price | US$35,000 a unit (US$20,000 in racks of 30), reported June 2025 | [12] |
| Remote access price | US$300 a unit a week, reported June 2025; the company's pages show no price in December 2026 | [12] [13] |
| Remote access | browser and Jupyter, or code deployed through the Python SDK; about a week to prepare a culture for a job; paid by card | [13] [14] |
| Culture lifetime | "up to 6 months" | [13] |

Not verified, because it sits behind a sign-up this run does not make: today's price, any academic rate,
minimum term, waiting time, terms of use.

### How neurons have been made to play games

- **DishBrain (Kagan et al. 2022)** [15], Pong. The ball's position went in on 8 sensory electrodes (which
  electrode for one axis, 4 to 40 Hz for the other). Activity in two motor regions moved the paddle up or
  down. A hit was followed by a predictable stimulus (100 Hz for 100 ms on all electrodes), a miss by an
  unpredictable one (random sites and timing for 4 seconds). Learning was measured as longer rallies in
  minutes 6 to 20 than in minutes 0 to 5, against media-only, no-input and random-noise controls.
- **Doom on a CL1 (early 2026)** [16]: an independent developer's public code (GPL-3.0) wraps the culture in
  a trained network. A PPO-trained encoder chooses the stimulation and a linear read-out turns spikes into
  actions. The repository says random or absent spikes gave no learning but carries no ablation data; a
  second public repository reproduces similar play with a 132-parameter network and no neurons [17].
  The lesson taken here: when a trained network sits on both sides of the neurons, it is hard to say what
  the neurons did. **This dive trains nothing.**

### The game: Descent ruled out, Doom used

Descent through DXX-Rebirth was checked first, as Pat asked, by reading the engine's source and
documents; nothing was built [18].

- No way in or out for a program: no scripting, remote control or bot interface, and no headless mode. The
  command line offers demo playback and little else.
- On a Mac the engine builds only with SDL 2 and OpenGL, and the build script refuses SDL 2 without OpenGL,
  so there is no software renderer and a visible window is needed.
- Driving it would mean patching the engine: hide the window, export each frame, inject controls, replace
  the real-time clock with a lock step, script the menus, and expose shields and score. Days, not hours.
- No existing learning environment for Descent was found on GitHub.
- Licences: the engine carries Parallax's clause forbidding "revenue-bearing purposes"; the shareware data
  may be passed on only unmodified and free of charge.

So the fallback applies: **Doom through ViZDoom 1.3.3** [19] (MIT for ViZDoom's own code), which installs
with pip, renders off screen, and ships the **Freedoom** game data (BSD 3-clause) [20] and its scenarios.
Nothing was bought and no game data was downloaded separately. Pong is not built: it would be a home-made
game.

The scenario is `take_cover` [19]: the player stands against the long wall of a room and can only step left
or right; monsters along the far wall throw fireballs; "+1 for every tic the agent is alive". It is the
Doom task closest to something a fly does: get out of the way of an object growing in its view.

## 2. The design

```mermaid
flowchart LR
    G[Doom take_cover<br/>ViZDoom, 320x240 grey, 120 degrees wide] --> E[Software eye<br/>24x18 cells, motion detectors,<br/>looming energy per half]
    E -->|pulses on 4 channels<br/>neurons.stim| API{{Cortical Labs API<br/>cl.open, loop, stim, spikes}}
    API -->|spikes on read channels<br/>tick.analysis.spikes| D[Decoder<br/>left minus right spikes,<br/>last 4 tics]
    D -->|step left, stay, step right| G
    API --- F[(Fly model<br/>138,639 neurons<br/>registered as the simulator's source)]
    API -.- R[(cl-sdk random source)]
    API -.- C[(a real CL1: not in this run)]
```

**The splice.** A CL1 program sees 64 channels: it sends pulses on some and reads spikes on others. Here
each channel used is given a pool of fly neurons, picked by cell type and side from the annotation table,
never by hand. A pulse on a channel is one input event on every neuron in its pool. A spike of any neuron
in a pool is a spike on its channel. The fly model is registered as the simulator's source of activity, so
the game program is an ordinary `cl` program and would run unchanged against a CL1.

| Channel | Direction | Pool (cell type, side) | Neurons | Why this type |
|---|---|---|---|---|
| 9 / 14 | stimulate | LPLC2, left / right | 108 / 102 | looming detectors that "terminate onto the giant fibre descending neurons" [21] |
| 10 / 13 | stimulate | LC4, left / right | 54 / 50 | looming-sensitive; with LPLC2 they "synapse directly onto the GF" [22] |
| 49 / 54 | read | DNa02, left / right | 1 / 1 | "the fly's turning velocity is linearly related to the right-left difference in DNa02 activity"; depolarised before the fly steers to the same side [23] |
| 50 / 53 | read | DNa01, left / right | 2 / 2 | steering, lower gain [23] |
| 51 / 52 | read | DNb05, left / right | 1 / 1 | correlated with steering to the same side [24] |
| 57 / 62 | read | DNg13, left / right | 1 / 1 | correlated with steering to the same side [24] |
| 41 / 46 | read | DNp01 (giant fibre), left / right | 1 / 1 | escape take-off; recorded, not used to steer [21] |

**Encoding (game to stimulation).** The frame is rendered 120 degrees wide and averaged into 24 by 18
cells, 5 degrees each, about the grain of a fly's eye. Each cell is compared with its own recent average,
neighbouring cells are correlated with a one-frame delay to give motion (the Hassenstein-Reichardt scheme),
and a looming unit at each cell responds when motion points away from it on two opposite sides at once,
the radial arrangement found in LPLC2 [21] reduced to its simplest form. In the unit tests a growing disc
scores more than three times a drifting one and a shrinking one scores nothing. Looming energy is summed
over the left and right halves of the view. Energy below 0.005 sends nothing; from there it scales to 4
pulses a tic (143 Hz, under the API's 200 Hz limit) at 0.18 or above. Left-half energy drives the left-eye channels. Pulses are biphasic, 160 microseconds a phase at
1 microamp, inside the API's limits; the stand-in ignores amplitude.

**Why the eye is software.** The connectome model cannot work out motion from brightness: direction
selectivity in the fly's T4 and T5 cells comes from fast excitation and slow inhibition arriving at
offset points [25] and from a specific chloride channel [26], and the model gives every neuron the same
time course. So the model starts at the looming detectors and the stage before them is ordinary arithmetic.

**Decoding (activity to action).** Each tic, spikes on the left read-out channels count for a step left
and spikes on the right for a step right. The action is the sign of the balance over the last 4 tics
(112 ms); a tie, including silence, is no step. The primary decoder uses DNa02 alone; a secondary one
uses DNa02, DNa01, DNb05 and DNg13.

**Timing.** One game tic is 700 samples of the API's 25 kHz clock, 28 ms of model time. The model steps
every 0.2 ms. Between episodes the model gets 560 ms of silence.

**The model.** Shiu et al.'s equations and parameters unchanged [5]: rest and reset −52 mV, threshold
−45 mV, membrane time constant 20 ms, synaptic time constant 5 ms, refractory period 2.2 ms, delay 1.8 ms,
0.275 mV per synapse, input events of 250 synapses' weight, no refractory period on input neurons.
Differences: numpy instead of Brian2, with the two linear equations solved exactly over each step; a 0.2 ms
step in place of 0.1 ms; input as pulses on a schedule in place of Poisson events.

**The other design, not built: fly model and culture in one loop.** The culture replaces the middle of
the pathway. The software eye and the fly's looming detectors produce the pulse trains; these go to a real
culture's sensory channels in place of the fly's central brain; the culture's motor-region spikes are
decoded as above. DishBrain's feedback is added: a predictable burst on all channels after each second
survived, four seconds of unpredictable stimulation after each hit. Run against the fly-only arm on the
same game seeds, it would show what the culture adds or loses compared with the fly's own wiring, and,
unlike the fly model, a culture can change with experience. It needs hardware, so it is part of the
question to Pat in section 7.

## 3. What was seen before this was written

- **The game without neurons.** Looming energy under random play on game seeds 1000 to 1019 (4,687 frames):
  75th percentile 0.005, 95th percentile 0.18. These two numbers set the encoder's floor and ceiling.
- **A reflex with no neurons**, 30 pilot episodes each on seeds 2000 to 2029, mean tics survived: standing
  still 162.5, random 206.8, stepping towards the looming side 220.6, stepping away from it 399.6. So the
  encoder carries usable information, and the direction of the step is what matters.
- **A first encoder that was wrong.** The first looming unit added outward motion over its four arms. A
  unit test showed it scored a shrinking disc as high as a growing one, so it was a motion detector, not
  a looming detector. It was replaced by the opposite-arms rule above and the two items above were redone.
  With the first encoder the same pilot gave 281.6 towards and 387.2 away.
- **The model against its own paper.** Twenty of the paper's 21 sugar-sensing neurons exist in release 783;
  driving them at 150 Hz for one second made the proboscis motor neuron MN9 fire at 66 Hz, and with no input
  the whole brain was silent. This is the paper's feeding result and is kept as a test of our implementation.
- **Speed.** About 1 ms of computing per 0.2 ms step for the whole brain.
- **The harness with a toy network** (ten input neurons wired straight to two outputs) and with cl-sdk's
  random source, on pilot seeds 2000 and 2001, to check the plumbing.
- **Pool sizes** in the table above.

Not seen: any activity of the read-out neurons in the fly model, any connection strength between the
input and output pools, any fly-model episode.

## 4. Hypotheses and decision rules

Fixed before the run. One outcome: **tics survived per episode**, capped at 2,100. **50 episodes per arm**,
game seeds 1 to 50, the same seeds in every arm, so comparisons are paired by seed. Neither the encoder,
the model nor the decoder uses random numbers, so each fly-model episode is fully determined by its seed.

| Arm | What sits behind the decoder |
|---|---|
| `random` | nothing: left, stay or right with equal chance each tic |
| `still` | nothing: never moves |
| `reflex` | nothing: steps away from the half with more looming energy |
| `cl_random` | cl-sdk's built-in random source through the same API loop, encoder and DNa02 decoder |
| `fly` | the fly model, DNa02 decoder |
| `fly_mirror` | the fly model, DNa02 decoder with left and right swapped |
| `fly_shuffled` | the fly model with every connection's target reassigned at random (source, sign and strength kept; seed 1809), DNa02 decoder |
| `fly_steer4` | the fly model, four-type decoder (secondary) |

For each comparison the statistic is the mean over seeds of (first arm − second arm), with a 95% interval
from 10,000 bootstrap resamples of the 50 seeds. "Higher" means the whole interval is above zero; "lower"
means it is all below; otherwise "no difference shown".

- **H1, it plays.** `fly` survives longer than `random`.
- **H2, the wiring matters.** `fly` survives longer than `fly_shuffled`.
- **H3, the direction matters.** `fly` survives longer than `fly_mirror`.

What will be said:

- "The fly model steers better than random" only if H1 holds.
- "And the connectome is the reason" only if H1, H2 and H3 all hold.
- If H1 holds but H2 or H3 does not, the result is "it moves, and moving helps, but the wiring is not shown
  to be why".
- If DNa02 never spikes in the `fly` arm, H1 is not supported and the reason given is a silent read-out;
  the arm is then the same as `still`.

No prediction is offered on which way H1 to H3 will go. The pathway from looming detectors to steering
neurons is not one the model has been tested on, and whether a walking fly turns away from a looming
object on one side is not established in what we could verify; the nearest evidence is from flight [27].

Reported beside them, not as tests of the question: `still`, `reflex` (what the encoder's information is
worth with no neurons), `cl_random` (Cortical Labs' own control), `fly_steer4` against `random` (secondary),
and the share of tics each arm spent stepping left, staying and stepping right.

**Descriptive probe, no hypothesis.** Outside the game: 500 ms of pulses at 143 Hz on the left-eye
channels only, then on the right only. Reported: spikes on each read channel, and, for all descending
neurons in the annotation table, which types fire and whether the same or the opposite side fires more.

**Learning is not tested, because this model cannot learn.** Its connection weights never change. The
task asks "does it learn or play at all"; this run can answer only "play". The read-out will say so.

## 5. What this cannot show, whatever the result

- Nothing about a real CL1 or living neurons. No culture is involved.
- Nothing about a real fly. The model is one fly's wiring with identical neurons; it omits everything
  listed under Shiu et al. above.
- Not that the fly "sees" Doom. Motion and looming are computed in software before the model.
- Not learning.
- One scenario, one encoder, one decoder chosen from the literature. A different read-out could do better
  or worse; none will be tried after the results are seen without being labelled exploratory.
- `take_cover` rewards movement of any kind a little (the pilot's random play beat standing still), which
  is one reason H2 and H3 exist.

## 6. If it were taken further

Listed so the read-out can refer to them; none is in this run. Replace the software eye with a trained
connectome model of the optic lobe [7], or drive T4 and T5 cells directly using the column maps behind
FlyWire's sign-in. Add a body. Try Descent with a patched engine. Put a culture in the loop (section 2).

## 7. Questions that are Pat's

Written up in full in the read-out, with costs as far as public sources give them:

1. **A real CL1 run.** It needs an account with Cortical Labs and money (US$300 a unit a week was the 2025
   press figure; today's price and terms are behind the sign-up).
2. **Using cl-sdk beyond this private spike.** Its licence is non-commercial. Running it here, privately,
   to answer a research question is within that; putting the result to commercial use may need Cortical
   Labs' permission.

## Sources

1. Dorkenwald et al., "Neuronal wiring diagram of an adult brain", Nature 634, 124 to 138 (2024). https://doi.org/10.1038/s41586-024-07558-y
2. Schlegel et al., "Whole-brain annotation and multi-connectome cell typing of Drosophila", Nature (2024), and its Supplementary Data 1. https://doi.org/10.1038/s41586-024-07686-5
3. FlyWire connectivity data, version 783, Zenodo record 10676866. https://zenodo.org/records/10676866
4. FlyWire Codex download page (sign-in wall seen 4 December 2026). https://codex.flywire.ai/api/download
5. Shiu and Spiller, Drosophila_brain_model (code, `model.py`, `Connectivity_783.parquet`, `Completeness_783.csv`, `example.ipynb`), commit 91bdd1e. https://github.com/philshiu/Drosophila_brain_model
6. Shiu et al., "A Drosophila computational brain model reveals sensorimotor processing", Nature (2024). https://doi.org/10.1038/s41586-024-07763-9
7. Lappalainen et al., "Connectome-constrained networks predict neural activity across the fly visual system", Nature (2024). https://doi.org/10.1038/s41586-024-07939-3 ; code https://github.com/TuragaLab/flyvis
8. Eon Systems, update on its embodied brain emulation (March 2026). https://eon.systems/updates/embodied-brain-emulation
9. Carboncopies Foundation, blog post on the Eon claim. https://carboncopies.org/Blog/Posts/FruitFlyNotUploaded/Post/ ; Preserving Hope, post on the same claim. https://preservinghope.substack.com/p/no-we-havent-uploaded-a-fly-yet
10. Cortical Labs, CL API documentation. https://docs.corticallabs.com and https://docs.corticallabs.com/cl.html
11. Cortical Labs, cl-sdk 1.0.0 (README, LICENSE, `src/cl/neurons.py`, `src/cl/sim/__init__.py`, `src/cl/analysis/_metrics/_mea_layout.py`). https://github.com/Cortical-Labs/cl-sdk and https://pypi.org/project/cl-sdk/
12. IEEE Spectrum, article on the CL1 going on sale, 3 June 2025. https://spectrum.ieee.org/biological-computer-for-sale
13. Cortical Labs, CL1 and Cortical Cloud pages (read 4 December 2026). https://corticallabs.com/cl1 and https://corticallabs.com/cloud
14. The Register, 14 March 2026. https://www.theregister.com/2026/03/14/cortical_labs_biological_cloud/
15. Kagan et al., "In vitro neurons learn and exhibit sentience when embodied in a simulated game-world", Neuron (2022). https://doi.org/10.1016/j.neuron.2022.09.001 (text read at https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182/)
16. Sean Cole, doom-neuron (README). https://github.com/SeanCole02/doom-neuron ; Popular Science, 2 March 2026. https://www.popsci.com/technology/human-brain-cell-computer-plays-doom/
17. Michael Ayles, braindoom (README). https://github.com/MichaelAyles/braindoom
18. DXX-Rebirth (COPYING.txt, Documentation/building.md, INSTALL.markdown, SConstruct, similar/misc/args.cpp), read 4 December 2026. https://github.com/dxx-rebirth/dxx-rebirth ; Descent shareware readme, section 10. https://discmaster.textfiles.com/view/6089/BestOfTheBestVol3.iso/games/disk566/readme.txt
19. ViZDoom 1.3.3 (README; default scenarios). https://github.com/Farama-Foundation/ViZDoom and https://vizdoom.farama.org/environments/default/
20. Freedoom, COPYING.adoc. https://github.com/freedoom/freedoom/blob/master/COPYING.adoc
21. Klapoetke et al., "Ultra-selective looming detection from radial motion opponency", Nature (2017). https://doi.org/10.1038/nature24626
22. Ache et al., "Neural basis for looming size and velocity encoding in the Drosophila giant fiber escape pathway", Current Biology (2019). https://doi.org/10.1016/j.cub.2019.01.079
23. Rayshubskiy et al., "Neural circuit mechanisms for steering control in walking Drosophila", eLife (2025). https://doi.org/10.7554/eLife.102230
24. Yang et al., "Fine-grained descending control of steering in walking Drosophila", Cell (2024). https://doi.org/10.1016/j.cell.2024.08.033
25. Gruntman et al., "Simple integration of fast excitation and offset, delayed inhibition computes directional selectivity in Drosophila", Nature Neuroscience (2018). https://doi.org/10.1038/s41593-017-0046-4
26. Groschner et al., "A biophysical account of multiplication by a single neuron", Nature (2022). https://doi.org/10.1038/s41586-022-04428-3
27. Tammero and Dickinson, "Spatial organization of visuomotor reflexes in Drosophila", Journal of Experimental Biology (2004). https://doi.org/10.1242/jeb.00724
28. OpenWorm ConnectomeToolbox, `cect/data/aconnectome_white_1986_whole.csv` at commit ffe5702 (MIT licence on the repository). https://github.com/openworm/ConnectomeToolbox
29. Varshney, Chen, Paniagua, Hall and Chklovskii, "Structural properties of the Caenorhabditis elegans neuronal network", PLoS Computational Biology (2011). https://doi.org/10.1371/journal.pcbi.1001066
30. Goodman, Hall, Avery and Lockery, "Active currents regulate sensitivity and dynamic range in C. elegans neurons", Neuron (1998). https://doi.org/10.1016/S0896-6273(00)81014-4
31. Lockery and Goodman, "The quest for action potentials in C. elegans neurons hits a plateau", Nature Neuroscience (2009). https://doi.org/10.1038/nn0409-377
32. Liu, Kidd, Dobosiewicz and Bargmann, "C. elegans AWA olfactory neurons fire calcium-mediated all-or-none action potentials", Cell (2018). https://doi.org/10.1016/j.cell.2018.08.018
33. Gendrel, Atlas and Hobert, "A cellular and regulatory map of the GABAergic nervous system of C. elegans", eLife (2016). https://doi.org/10.7554/eLife.17686
34. Kaplan and Horvitz, PNAS (1993). https://doi.org/10.1073/pnas.90.6.2227 ; Hilliard, Bargmann and Bazzicalupo, Current Biology (2002). https://doi.org/10.1016/S0960-9822(02)00813-8 ; Troemel, Kimmel and Bargmann, Cell (1997). https://doi.org/10.1016/S0092-8674(00)80399-2 ; Sambongi et al., NeuroReport (1999). https://doi.org/10.1097/00001756-199903170-00017
35. Gray, Hill and Bargmann, "A circuit for navigation in Caenorhabditis elegans", PNAS (2005). https://doi.org/10.1073/pnas.0409009101 ; Yeon et al., PLoS Biology (2018). https://doi.org/10.1371/journal.pbio.2004929
36. Gleeson et al., "c302: a multiscale framework for modelling the nervous system of Caenorhabditis elegans", Philosophical Transactions of the Royal Society B (2018). https://doi.org/10.1098/rstb.2017.0379
37. Kunert, Shlizerman and Kutz, BMC Neuroscience 14 (Suppl 1), P229 (2013). https://doi.org/10.1186/1471-2202-14-S1-P229
38. Wagenaar, Pine and Potter, "An extremely rich repertoire of bursting patterns during the development of cortical cultures", BMC Neuroscience (2006). https://doi.org/10.1186/1471-2202-7-11 ; Tsodyks, Uziel and Markram, Journal of Neuroscience (2000). https://doi.org/10.1523/JNEUROSCI.20-01-j0003.2000 ; Masquelier and Deco, PLoS ONE (2013). https://doi.org/10.1371/journal.pone.0075824
39. Izhikevich, "Solving the distal reward problem through linkage of STDP and dopamine signaling", Cerebral Cortex (2007). https://doi.org/10.1093/cercor/bhl152 ; Frémaux and Gerstner, "Neuromodulated spike-timing-dependent plasticity, and theory of three-factor learning rules", Frontiers in Neural Circuits (2016). https://doi.org/10.3389/fncir.2015.00085
40. Brian2 user guide, "Refractoriness" (stable documentation, read 8 December 2026). https://brian2.readthedocs.io/en/stable/user/refractoriness.html
