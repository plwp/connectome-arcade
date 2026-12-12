/* The worm model and a two-paddle Pong, for the browser.

   The network is `dives.spiking.engine` with every extra off (leaky integrate-and-fire neurons, 0.2 ms
   steps, 32-bit arithmetic); the worm's side of the game, its senses and its paddle drive are
   `dives.pong.game` (second-pass rules) and `dives.pong.session`. tests/pong/test_pong_play.py holds this
   file to both: the same spikes, and the same game tick for tick when the far wall returns every ball.
   What is new is the far wall: a second paddle, moved by a person. */
(function (root) {
  "use strict";
  var f = Math.fround;

  // ---- the network -------------------------------------------------------------------------------
  // d: n, indptr, post, w (connections grouped by sender), c (v_0, v_rst, v_th, membrane decay, synaptic
  // decay, gain: six 32-bit numbers), delay and refractory period in steps, kick in mV
  function Net(d) {
    this.n = d.n; this.indptr = d.indptr; this.post = d.post; this.w = Float32Array.from(d.w);
    this.c = Float32Array.from(d.c); this.delay = d.delay; this.kickMv = f(d.kick);
    this.rfc = new Int16Array(d.n).fill(d.refractory);
    this.acc = new Float64Array(d.n); this.seen = new Uint8Array(d.n);
    this.touched = new Int32Array(d.n); this.fired = new Int32Array(d.n);
    this.reset();
  }
  Net.prototype.reset = function () {
    this.v = new Float32Array(this.n).fill(this.c[0]); this.g = new Float32Array(this.n);
    this.refr = new Int16Array(this.n); this.buf = new Float32Array(this.delay * this.n); this.t = 0;
  };
  Net.prototype.noRefractory = function (cells) { for (var k = 0; k < cells.length; k++) this.rfc[cells[k]] = 0; };
  Net.prototype.kick = function (cells) {            // an input pulse: straight onto the membrane, unless refractory
    for (var k = 0; k < cells.length; k++) { var i = cells[k]; if (this.refr[i] === 0) this.v[i] = f(this.v[i] + this.kickMv); }
  };
  Net.prototype.run = function (steps, out) {         // appends the neuron of every spike to `out`
    var n = this.n, v = this.v, g = this.g, refr = this.refr, c = this.c, w = this.w, post = this.post, indptr = this.indptr;
    var v0 = c[0], vRst = c[1], vTh = c[2], ev = c[3], eg = c[4], kg = c[5];
    var acc = this.acc, seen = this.seen, touched = this.touched, fired = this.fired;
    for (var s = 0; s < steps; s++) {
      var base = ((this.t + s) % this.delay) * n, nFired = 0, i, k;
      for (i = 0; i < n; i++) {
        var gi = f(g[i] + this.buf[base + i]);
        this.buf[base + i] = 0;
        if (refr[i] === 0) { v[i] = f(f(v0 + f(f(v[i] - v0) * ev)) + f(gi * kg)); g[i] = f(gi * eg); }
        else refr[i]--;
        if (v[i] > vTh) fired[nFired++] = i;
      }
      var nTouched = 0;
      for (k = 0; k < nFired; k++) {
        i = fired[k]; v[i] = vRst; g[i] = 0; refr[i] = this.rfc[i];
        for (var e = indptr[i]; e < indptr[i + 1]; e++) {
          var j = post[e];
          if (!seen[j]) { seen[j] = 1; touched[nTouched++] = j; }
          acc[j] += w[e];
        }
        out.push(i);
      }
      for (k = 0; k < nTouched; k++) {                // arrives `delay` steps on: this slot is read again then
        var q = touched[k]; this.buf[base + q] = f(this.buf[base + q] + f(acc[q])); acc[q] = 0; seen[q] = 0;
      }
    }
    this.t += steps;
  };

  // ---- the game ----------------------------------------------------------------------------------
  var G = { COURT: 600, PADDLE: 250, SERVE_X: 300, BALL_DX: 2, SERVE_DY: 2, FACE: 10, SPEED_KEPT: 0.9,
            TICS_PER_SECOND: 100, STEPS_PER_TIC: 50,
            KICK: 0.2, RATE_START: 0.2, RATE_KEPT: 0.999, RATE_STEP: 0.001, RATE_FLOOR: 0.02,
            RATE_MIN_HZ: 4, RATE_MAX_HZ: 40, SITES: 8 };

  // The worm's paddle on the wall x = 0, exactly as the second pass played it; a person's paddle of height
  // `o.human` on the wall x = COURT. o.serve() gives a serve's sideways speed; o.pause is the stop after a
  // point, in tics; o.spin is how much the place a ball meets the person's paddle bends its path (0: none).
  // o.serveTo: "far" always serves away from the worm (the registered game); "loser" serves to whoever
  // just lost the point.
  function Game(o) {
    this.o = o; this.speed = 0; this.judged = null; this.tic = 0; this.holdTics = 0;
    this.human = (G.COURT - o.human) / 2; this.score = { worm: 0, human: 0 }; this.toward = 1;
    this.serve();
  }
  Game.prototype.serve = function () {
    this.x = G.SERVE_X; this.y = G.COURT / 2; this.dx = this.toward * G.BALL_DX; this.dy = this.o.serve();
    this.paddle = (G.COURT - G.PADDLE) / 2; this.speed = 0;
  };
  Game.prototype.frozen = function () { return this.holdTics > 0 || this.judged === "miss"; };
  // one tic: the worm's paddle is kicked, the person's paddle is put at `humanTop`, the ball moves.
  // Returns "hit" or "miss" (the worm's), "return" or "out" (the person's), or null.
  Game.prototype.step = function (kick, humanTop) {
    this.tic++;
    this.human = Math.min(Math.max(humanTop, 0), G.COURT - this.o.human);
    if (this.holdTics) { this.holdTics--; return null; }
    this.speed = G.SPEED_KEPT * this.speed + kick;
    this.paddle = Math.min(Math.max(this.paddle + this.speed, 0), G.COURT - G.PADDLE);
    if (this.paddle <= 0 || this.paddle >= G.COURT - G.PADDLE) this.speed = 0;
    var judged = this.judged; this.judged = null;
    if (judged === "hit") { this.x = G.FACE; this.dx = -this.dx; }
    else if (judged === "miss") {
      this.score.human++; if (this.o.serveTo === "loser") this.toward = -1;
      this.serve(); this.holdTics = this.o.pause;
    }
    this.x += this.dx; this.y += this.dy;
    // past a side wall the ball heads back in from where it is (the registered game's turn; said this way so
    // that a ball bent outward by the person's paddle in a corner still comes back)
    if (this.y < 0) this.dy = Math.abs(this.dy); else if (this.y > G.COURT) this.dy = -Math.abs(this.dy);
    var event = null;
    if (this.x >= G.COURT) {
      var off = Math.min(Math.max(this.y, 0), G.COURT) - this.human;      // the ball can be a unit or two past a side wall as it turns
      if (off >= 0 && off <= this.o.human) {
        this.x = 2 * G.COURT - this.x; this.dx = -this.dx; event = "return";
        if (this.o.spin) {                              // met off-centre, the ball leaves at more of an angle,
          var bend = (off / this.o.human - 0.5) * 2 * this.o.spin * G.SERVE_DY;      // never steeper than a serve can be
          this.dy = Math.min(Math.max(this.dy + bend, -G.SERVE_DY), G.SERVE_DY);
        }
      } else {
        this.score.worm++; if (this.o.serveTo === "loser") this.toward = 1;
        this.serve(); this.holdTics = this.o.pause; event = "out";
      }
    } else if (this.dx < 0 && this.x <= G.FACE && this.y - this.paddle >= 0 && this.y - this.paddle <= G.PADDLE) {
      this.judged = "hit";
    } else if (this.dx < 0 && this.x <= 0) {
      this.judged = "miss";
    }
    return this.judged || event;
  };

  function siteOf(ballY, paddle) {                    // which of the eight sites: the ball against the paddle's centre
    var half = G.COURT / 2, k = Math.floor((ballY - (paddle + G.PADDLE / 2) + half) / (2 * half / G.SITES));
    return Math.min(Math.max(k, 0), G.SITES - 1);
  }
  function rateOf(ballX) {                            // pulses a second: 4 at the far wall, 40 at the worm's
    return G.RATE_MIN_HZ + (G.RATE_MAX_HZ - G.RATE_MIN_HZ) * (1 - Math.min(Math.max(ballX / G.COURT, 0), 1));
  }

  // The kick to the paddle's speed from a tic's spikes on the up and down neurons (session.Kick): each
  // side's spikes count for less the busier that side has been, and a side gone silent is not let below a floor.
  function Drive() { this.up = G.RATE_START; this.down = G.RATE_START; }
  Drive.prototype.kick = function (up, down) {
    this.up = Math.max(G.RATE_KEPT * this.up + G.RATE_STEP * up, G.RATE_FLOOR);
    this.down = Math.max(G.RATE_KEPT * this.down + G.RATE_STEP * down, G.RATE_FLOOR);
    return G.KICK * (up / this.up - down / this.down);
  };

  // ---- the worm at the game ----------------------------------------------------------------------
  // roles: sites (eight lists of neurons), up, down. Each tic: the pulse asked for last tic lands, the
  // network runs 10 ms, its up and down neurons' spikes kick the paddle, the game steps, and the ball's
  // place is sent as a pulse to one site, more often the nearer the ball.
  function Match(net, roles, o) {
    this.net = net; this.roles = roles; this.game = new Game(o);
    this.isUp = new Uint8Array(net.n); this.isDown = new Uint8Array(net.n);
    var k;
    for (k = 0; k < roles.up.length; k++) this.isUp[roles.up[k]] = 1;
    for (k = 0; k < roles.down.length; k++) this.isDown[roles.down[k]] = 1;
    for (k = 0; k < roles.sites.length; k++) net.noRefractory(roles.sites[k]);
    this.drive = new Drive(); this.carry = 0; this.due = -1;
    this.spikes = [];
  }
  Match.prototype.tic = function (humanTop) {
    var net = this.net, g = this.game, spikes = this.spikes, up = 0, down = 0, k;
    spikes.length = 0;
    if (this.due >= 0) net.kick(this.roles.sites[this.due]);
    net.run(G.STEPS_PER_TIC, spikes);
    for (k = 0; k < spikes.length; k++) { up += this.isUp[spikes[k]]; down += this.isDown[spikes[k]]; }
    var event = g.step(this.drive.kick(up, down), humanTop);
    if (event === "miss" || event === "out") this.carry = 0;
    this.due = -1;
    if (!g.frozen()) {
      this.carry += rateOf(g.x) / G.TICS_PER_SECOND;
      if (this.carry >= 1) { this.carry -= 1; this.due = siteOf(g.y, g.paddle); }
    }
    return { event: event, up: up, down: down, site: this.due };
  };

  // ---- the body ----------------------------------------------------------------------------------
  // The replay viewer's muscles: a motor neuron's spike adds to the muscle rows it has junctions on (takes
  // away where it relaxes them), back and belly apart; a muscle's activation fades by 0.905 a tic, a time
  // constant of a tenth of a second of game time. junctions: [neuron, row, pull on the back, pull on the belly].
  // `full`: the pull at which a stretch is bent about three quarters of the way; the viewer's 150 unless given
  function Muscles(n, rows, junctions, full) {
    this.full = full || 150; this.rows = rows; this.back = new Float32Array(rows); this.belly = new Float32Array(rows); this.wires = [];
    for (var i = 0; i < n; i++) this.wires.push([]);
    for (var k = 0; k < junctions.length; k++) this.wires[junctions[k][0]].push(junctions[k]);
  }
  Muscles.prototype.tic = function (spikes) {
    var g, k, q;
    for (g = 0; g < this.rows; g++) { this.back[g] *= 0.905; this.belly[g] *= 0.905; }
    for (k = 0; k < spikes.length; k++) {
      var w = this.wires[spikes[k]];
      for (q = 0; q < w.length; q++) { this.back[w[q][1]] += w[q][2]; this.belly[w[q][1]] += w[q][3]; }
    }
  };
  // the bend a stretch of the body is heading for, in radians: the back's muscles against the belly's
  Muscles.prototype.want = function (g) { return 0.3 * Math.tanh((Math.max(0, this.back[g]) - Math.max(0, this.belly[g])) / this.full); };
  Muscles.prototype.rest = function () { this.back.fill(0); this.belly.fill(0); };

  // ---- the clock ---------------------------------------------------------------------------------
  // How many game tics to play for `ms` of the wall clock at `speed` times the game's own pace, however
  // often the browser draws. At most `most` at once: a long stall is dropped, not caught up.
  function Pacer(most) { this.owed = 0; this.most = most; }
  Pacer.prototype.take = function (ms, speed) {
    this.owed += ms * speed * G.TICS_PER_SECOND / 1000;
    var n = Math.min(Math.floor(this.owed + 1e-9), this.most);        // sixty sixtieths make a whole
    this.owed = n === this.most ? 0 : this.owed - n;
    return n;
  };
  Pacer.prototype.stop = function () { this.owed = 0; };

  var api = { Net: Net, Game: Game, Match: Match, Drive: Drive, Muscles: Muscles, Pacer: Pacer, siteOf: siteOf, rateOf: rateOf, G: G };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.WormPong = api;
})(typeof self !== "undefined" ? self : this);
