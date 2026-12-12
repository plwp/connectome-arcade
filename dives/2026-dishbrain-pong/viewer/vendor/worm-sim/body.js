/* The body of the worm from worm-sim (https://github.com/heyseth/worm-sim, commit 32a3240b9d, MIT licence:
 * see LICENSE.md beside this file). This is `PhysicsWorm` exactly as it stands in that project's js/main.js,
 * lines 174 to 339, cut out from the page code around it. The one line added is the next one: the
 * constructor reads the size of the view to choose a starting place, and here the page sets that. */
var VIEW = VIEW || { w: 0, h: 0 };

var PhysicsWorm = function (numNodes, segmentLength) {
	this.nodes = [];
	this.segmentLength = segmentLength;

	// Initialize nodes in a random orientation to break global bias
	var startX = VIEW.w / 2;
	var startY = VIEW.h / 2;
	var startAngle = Math.random() * Math.PI * 2;
	for (var i = 0; i < numNodes; i++) {
		this.nodes.push({
			x: startX + Math.cos(startAngle) * i * segmentLength,
			y: startY + Math.sin(startAngle) * i * segmentLength,
			vx: 0,
			vy: 0,
		});
	}

	/**
	 * Advances the body one physics step. At the worm's size inertia is negligible, so the body is
	 * overdamped: each node moves at a velocity set by the force on it and by resistive drag that is
	 * much higher sideways than lengthwise, as for a worm crawling in an agar groove.
	 */
	this.update = function (segmentActivations) {
		var SUBSTEPS = 8;
		var dt = 0.75;
		var k_bend = 100; // Bending stiffness of body and muscles, per radian
		var BEND_MAX = 0.4; // Joint angle (radians) the muscles reach at full one-sided contraction
		var k_repel = 1.2;
		var DRAG_RATIO = 30; // Sideways to lengthwise drag; roughly 10-40 for crawling on agar
		var LENGTH_ITERATIONS = 3;

		var nodes = this.nodes;
		var numSegments = nodes.length - 1;
		this.segmentBends = [];

		// Target joint angles from the muscles, which run the full length of the body
		var targets = [];
		for (var i = 1; i < numSegments; i++) {
			var activationIdx = Math.min(segmentActivations.length - 1, Math.floor((i / numSegments) * segmentActivations.length));
			var activation = segmentActivations[activationIdx];
			var dorsal = activation.dorsal || 0;
			var ventral = activation.ventral || 0;
			// Steering is not added here: the worm turns only by bending its head more to one side
			targets[i] = BEND_MAX * (ventral - dorsal) / (ventral + dorsal + 0.6);
		}

		// Self-repulsion so the body cannot pass through itself. It changes slowly, so it is worked
		// out once per step rather than every substep.
		for (var i = 0; i < nodes.length; i++) {
			nodes[i].px = nodes[i].x;
			nodes[i].py = nodes[i].y;
			nodes[i].rx = 0;
			nodes[i].ry = 0;
		}
		for (var i = 0; i < nodes.length; i++) {
			for (var j = i + 2; j < nodes.length; j++) {
				var n1 = nodes[i];
				var n2 = nodes[j];
				var dx = n2.x - n1.x;
				var dy = n2.y - n1.y;
				var distSq = dx * dx + dy * dy;
				var minDist = 12;
				if (distSq < minDist * minDist) {
					var dist = Math.sqrt(distSq) || 1;
					var f = (minDist - dist) * k_repel;
					var fx = (dx / dist) * f;
					var fy = (dy / dist) * f;
					n1.rx -= fx;
					n1.ry -= fy;
					n2.rx += fx;
					n2.ry += fy;
				}
			}
		}

		for (var step = 0; step < SUBSTEPS; step++) {
			for (var i = 0; i < nodes.length; i++) {
				var node = nodes[i];
				node.fx = node.rx;
				node.fy = node.ry;
				// Unit tangent along the body at this node, used for drag
				var a = nodes[Math.max(0, i - 1)];
				var b = nodes[Math.min(numSegments, i + 1)];
				var tl = Math.sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)) || 1;
				node.tx = (a.x - b.x) / tl;
				node.ty = (a.y - b.y) / tl;
			}

			// 1. Bending: muscles set each joint's target angle and body stiffness pulls toward it
			for (var i = 1; i < numSegments; i++) {
				var prevNode = nodes[i - 1];
				var currNode = nodes[i];
				var nextNode = nodes[i + 1];
				var v1x = currNode.x - prevNode.x;
				var v1y = currNode.y - prevNode.y;
				var v2x = nextNode.x - currNode.x;
				var v2y = nextNode.y - currNode.y;
				var len1 = Math.sqrt(v1x * v1x + v1y * v1y) || 1;
				var len2 = Math.sqrt(v2x * v2x + v2y * v2y) || 1;
				var cross = v1x * v2y - v1y * v2x;

				// Sine of the joint angle, positive toward the ventral side
				this.segmentBends[i] = cross / (len1 * len2);

				var angle = Math.atan2(cross, v1x * v2x + v1y * v2y);
				var torque = k_bend * (targets[i] - angle);

				// Apply the torque as a force couple on the two segments
				var f1x = (-v1y / len1) * torque / len1;
				var f1y = (v1x / len1) * torque / len1;
				var f2x = (-v2y / len2) * torque / len2;
				var f2y = (v2x / len2) * torque / len2;
				prevNode.fx += f1x;
				prevNode.fy += f1y;
				nextNode.fx += f2x;
				nextNode.fy += f2y;
				currNode.fx -= f1x + f2x;
				currNode.fy -= f1y + f2y;
			}

			// 2. Resistive drag. This is the only thing that turns the bending wave into motion, so a
			// wave travelling head to tail moves the worm forward and tail to head moves it backward.
			for (var i = 0; i < nodes.length; i++) {
				var node = nodes[i];
				var fAlong = node.fx * node.tx + node.fy * node.ty;
				var fAcross = (node.fy * node.tx - node.fx * node.ty) / DRAG_RATIO;
				node.x += (fAlong * node.tx - fAcross * node.ty) * dt;
				node.y += (fAlong * node.ty + fAcross * node.tx) * dt;
			}

			// 3. Segment length. Each node gives way in proportion to how easily it moves in that
			// direction, so holding the body together does not bypass the drag.
			for (var iter = 0; iter < LENGTH_ITERATIONS; iter++) {
				for (var i = 0; i < numSegments; i++) {
					var n1 = nodes[i];
					var n2 = nodes[i + 1];
					var dx = n2.x - n1.x;
					var dy = n2.y - n1.y;
					var dist = Math.sqrt(dx * dx + dy * dy);
					if (!dist) continue;
					dx /= dist;
					dy /= dist;
					// Displacement of each node per unit push along (dx, dy), given its drag
					var a1 = dx * n1.tx + dy * n1.ty;
					var b1 = (dy * n1.tx - dx * n1.ty) / DRAG_RATIO;
					var m1x = a1 * n1.tx - b1 * n1.ty;
					var m1y = a1 * n1.ty + b1 * n1.tx;
					var a2 = dx * n2.tx + dy * n2.ty;
					var b2 = (dy * n2.tx - dx * n2.ty) / DRAG_RATIO;
					var m2x = a2 * n2.tx - b2 * n2.ty;
					var m2y = a2 * n2.ty + b2 * n2.tx;
					var lambda = (dist - this.segmentLength) / (m1x * dx + m1y * dy + m2x * dx + m2y * dy);
					n1.x += m1x * lambda;
					n1.y += m1y * lambda;
					n2.x -= m2x * lambda;
					n2.y -= m2y * lambda;
				}
			}
		}

		for (var i = 0; i < nodes.length; i++) {
			nodes[i].vx = nodes[i].x - nodes[i].px;
			nodes[i].vy = nodes[i].y - nodes[i].py;
		}
	};
};
