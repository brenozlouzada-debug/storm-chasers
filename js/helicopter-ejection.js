/**
 * helicopter-ejection.js — a crew escape system for a Three.js helicopter, modelled on the sequence of
 * the K-37-800 extraction system in the Kamov Ka-50 / Ka-52: the rotor blades are blown off first so the
 * crew can't be hit by them, then the canopy, then a rocket pulls each seat out, and a parachute opens.
 *
 *   T+0.00 s  rotor jettison    explosive bolts free every main-rotor blade; each flies off with the
 *                                speed it had at that instant (v = ω × r) plus an outward kick, still spinning
 *   T+0.15 s  canopy jettison   the canopy panels are blown up and away, tumbling
 *   T+0.30 s  extraction        each seat leaves on a rocket, angled apart when there are two seats
 *   T+1.20 s  parachute         the canopy streams out and inflates, the empty seat falls away, the fall
 *                                slows to a steady glide, and the pilot can steer (WASD / arrow keys)
 *
 * The empty helicopter has no controls any more: it pitches, rolls and spins down until it hits the ground.
 *
 * ---------------------------------------------------------------------------------------------------------
 * ASSUMPTIONS
 *  • Three.js r150+ (ES module `three`), y up, metres and seconds. Your helicopter is modelled with its
 *    nose along its local −Z, its right side along +X and its top along +Y.
 *  • The helicopter is a THREE.Group that is a direct child of the scene. Before the handle is pulled your
 *    own flight model moves it; from then on this system does (check `ownsAirframe`).
 *  • You call `update(dt)` every frame from your requestAnimationFrame loop (dt in seconds).
 *  • Moving parts use small built-in rigid-body maths (gravity, air drag, spin, ground contact against any
 *    height function). To use a physics engine (Rapier, cannon-es…) instead, pass `bodyFactory`: it gets
 *    each object as it is let go and returns something with the KinematicBody interface below.
 *
 * EXPECTED OBJECT HIERARCHY
 *
 *   scene
 *   └── helicopter : THREE.Group           the airframe (direct child of the scene)
 *       ├── rotor : THREE.Object3D         main rotor head, turning about its own +Y axis
 *       │   └── … rotorBlades[]            one Object3D per blade, at any depth under the rotor
 *       ├── canopy : Object3D (or several) the glazing / hatches the canopy charges blow off
 *       └── pilotSeats[i].seat : Object3D  a seat, with the person in it:
 *           └── pilotSeats[i].pilot        (optional) the pilot; leaves the seat when the parachute opens
 *
 *   Coaxial rotors (a real Ka-50) work too: give each blade its own hub and speed,
 *   `rotorBlades: [{ object: blade, hub: upperRotor, omega: +40 }, { object: blade2, hub: lowerRotor, omega: -40 }, …]`.
 *
 * MINIMAL USAGE
 *
 *   import { HelicopterEjectionSystem } from './js/helicopter-ejection.js';
 *   const ejection = new HelicopterEjectionSystem({
 *     scene, camera, helicopter,
 *     rotor, rotorBlades, canopy,
 *     pilotSeats: [{ seat: leftSeat, pilot: leftPilot }, { seat: rightSeat, pilot: rightPilot }],
 *     rotorOmega: () => 40,                          // rad/s about the rotor's +Y right now
 *     helicopterVelocity: () => myVelocity,          // world m/s of the airframe right now
 *     groundHeight: (x, z) => 0,                     // your terrain
 *   });
 *   addEventListener('keydown', (e) => { if (e.code === 'KeyX') ejection.trigger(); });   // one use only
 *   function loop() {
 *     const dt = Math.min(clock.getDelta(), 0.05);
 *     if (!ejection.ownsAirframe) flyMyHelicopter(dt);
 *     ejection.update(dt);
 *     renderer.render(scene, camera);
 *     requestAnimationFrame(loop);
 *   }
 *
 * A complete real use is section 20d of the Tornado Field game (index.html next to this folder).
 * ---------------------------------------------------------------------------------------------------------
 */
import * as THREE from 'three';

const UP = new THREE.Vector3(0, 1, 0);
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const damp = (rate, dt) => 1 - Math.exp(-rate * dt);              // fraction to close in one step of exponential smoothing
const easeOutBack = (t) => { const c = 1.6; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); };

// scratch objects, so the update loop allocates nothing
const _v1 = new THREE.Vector3(), _v2 = new THREE.Vector3(), _v3 = new THREE.Vector3(), _v4 = new THREE.Vector3();
const _q1 = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _m1 = new THREE.Matrix4(), _m2 = new THREE.Matrix4();
const _box = new THREE.Box3(), _bounds = new THREE.Box3(), _euler = new THREE.Euler();

/** The default timeline of the K-37-800 sequence (seconds after the handle is pulled). */
export const KA50_TIMELINE = Object.freeze({ rotorJettison: 0, canopyJettison: 0.15, extraction: 0.3, parachute: 1.2 });

/**
 * The box round the vertices a geometry actually draws. Three's own boundingBox covers the whole position
 * buffer, which is wrong for a panel that shares its vertices with a bigger mesh (a door cut out of a
 * fuselage): those are measured through the index instead. Cached per geometry.
 */
const _geometryBounds = new WeakMap(), _gv = new THREE.Vector3();
function geometryBounds(geometry) {
  let box = _geometryBounds.get(geometry);
  if (box) return box;
  const position = geometry.attributes.position, index = geometry.index;
  if (index && position && index.count < position.count * 3) {
    box = new THREE.Box3();
    const start = Math.max(0, geometry.drawRange.start), end = Math.min(index.count, start + geometry.drawRange.count);
    for (let i = start; i < end; i++) box.expandByPoint(_gv.fromBufferAttribute(position, index.getX(i)));
  } else {
    if (!geometry.boundingBox) geometry.computeBoundingBox();
    box = geometry.boundingBox;
  }
  _geometryBounds.set(geometry, box);
  return box;
}

/**
 * Bounding box of the meshes under `root`, in root's own coordinates. Hidden children are left out
 * (a hidden rotor disc, say), but `root` itself counts even while it is hidden.
 */
export function localBounds(root, target = new THREE.Box3()) {
  target.makeEmpty();
  root.updateWorldMatrix(true, true);
  _m1.copy(root.matrixWorld).invert();
  const visit = (object) => {
    if (object !== root && !object.visible) return;
    if ((object.isMesh || object.isSkinnedMesh) && object.geometry?.attributes.position) {
      _box.copy(geometryBounds(object.geometry)).applyMatrix4(_m2.multiplyMatrices(_m1, object.matrixWorld));
      target.union(_box);
    }
    for (const child of object.children) visit(child);
  };
  visit(root);
  if (target.isEmpty()) target.setFromCenterAndSize(_v1.set(0, 0, 0), _v2.set(0.2, 0.2, 0.2));
  return target;
}

// =========================================================================================================
// KinematicBody — a light rigid body that moves one Object3D (a direct child of the scene)
// =========================================================================================================
/**
 * The interface a physics-engine adapter from `bodyFactory` must offer as well:
 *   velocity, angularVelocity : THREE.Vector3 (world, m/s and rad/s)
 *   position                  : THREE.Vector3 (world centre of mass), quaternion : THREE.Quaternion
 *   mass                      : number (kg)
 *   applyForce(f) / applyImpulse(j)   world vectors (N, N·s) through the centre of mass
 *   step(dt, env)             advance and write the pose back to the object (env: see `#env`)
 *   onGround, resting, lastImpact     contact state the system reads
 *   dispose()                 optional
 */
export class KinematicBody {
  constructor(object, options = {}) {
    this.object = object;
    this.mass = options.mass ?? 50;
    this.dragArea = options.dragArea ?? 0.5;            // drag coefficient × frontal area, m²
    this.angularDamping = options.angularDamping ?? 0.3; // spin lost per second (air), on top of ground friction
    this.restitution = options.restitution ?? 0.25;    // how much it bounces
    this.friction = options.friction ?? 0.7;
    this.settle = options.settle ?? true;              // tip over to lie flat once it stops on the ground
    this.gravityScale = 1;
    this.velocity = new THREE.Vector3();
    this.angularVelocity = new THREE.Vector3();
    this.force = new THREE.Vector3();
    this.onGround = false;
    this.resting = false;
    this.lastImpact = 0;                                // the last speed it hit the ground at (m/s)
    object.updateWorldMatrix(true, true);
    this.quaternion = object.quaternion.clone();
    this.bounds = new THREE.Box3();
    this.com = new THREE.Vector3();
    this.position = new THREE.Vector3();
    this.corners = Array.from({ length: 8 }, () => new THREE.Vector3());
    this.refreshBounds(true);
  }

  /** Re-measure the object (call after it changes shape, e.g. a pilot's legs swinging down). */
  refreshBounds(moveCentre = false) {
    localBounds(this.object, this.bounds);
    if (moveCentre) {
      this.bounds.getCenter(this.com);
      this.position.copy(this.com).applyMatrix4(this.object.matrixWorld);
    }
    const { min, max } = this.bounds;
    this.corners.forEach((c, i) => c.set(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z));
    const size = this.bounds.getSize(_v1);
    this.flatAxis = size.x <= size.y && size.x <= size.z ? 0 : size.y <= size.z ? 1 : 2;   // the thinnest way through it
  }

  applyForce(force) { this.force.add(force); }
  applyImpulse(impulse) { this.velocity.addScaledVector(impulse, 1 / this.mass); }

  /** A point given in the object's coordinates, in the world, using the body's current pose. */
  worldPoint(local, out) {
    return out.copy(local).sub(this.com).multiply(this.object.scale).applyQuaternion(this.quaternion).add(this.position);
  }

  step(dt, env) {
    if (this.resting) { this.force.set(0, 0, 0); return; }
    // Forces: what was applied, gravity, and quadratic air drag against the wind
    const acc = _v1.copy(this.force).divideScalar(this.mass);
    acc.y -= env.gravity * this.gravityScale;
    if (this.dragArea > 0) {
      const air = _v2.copy(this.velocity).sub(env.windAt(this.position, _v3));
      acc.addScaledVector(air, (-0.5 * env.airDensity * this.dragArea * air.length()) / this.mass);
    }
    this.velocity.addScaledVector(acc, dt);
    this.position.addScaledVector(this.velocity, dt);
    this.force.set(0, 0, 0);
    // Spin
    const w = this.angularVelocity.length();
    if (w > 1e-6) this.quaternion.premultiply(_q1.setFromAxisAngle(_v1.copy(this.angularVelocity).divideScalar(w), w * dt)).normalize();
    this.angularVelocity.multiplyScalar(Math.exp(-this.angularDamping * dt));
    this.collideGround(dt, env.groundHeight);
    this.sync();
  }

  /** Lowest point against the ground: how far below it (negative) or above it (positive) */
  groundGap(groundHeight) {
    let gap = Infinity;
    for (const corner of this.corners) {
      const p = this.worldPoint(corner, _v4);
      gap = Math.min(gap, p.y - groundHeight(p.x, p.z));
    }
    return gap;
  }

  collideGround(dt, groundHeight) {
    const gap = this.groundGap(groundHeight);
    this.onGround = gap < 0.02;
    if (gap >= 0) return;
    this.position.y -= gap;                                  // push it back out of the ground
    if (this.velocity.y < 0) {
      this.lastImpact = -this.velocity.y;
      this.velocity.y = this.lastImpact * this.restitution;
      if (this.velocity.y < 0.8) this.velocity.y = 0;
      this.angularVelocity.multiplyScalar(0.6);
    }
    const grip = Math.exp(-this.friction * 5 * dt);          // sliding and rolling to a stop
    this.velocity.x *= grip;
    this.velocity.z *= grip;
    this.angularVelocity.multiplyScalar(Math.exp(-6 * dt));
    if (!this.settle) return;
    // Slow enough: tip over until its thinnest side faces up, then lie still
    if (this.velocity.length() < 1.5) {
      const axis = _v1.set(0, 0, 0).setComponent(this.flatAxis, 1).applyQuaternion(this.quaternion);
      if (axis.y < 0) axis.negate();
      _q1.setFromUnitVectors(axis, UP);
      const angle = 2 * Math.acos(clamp(Math.abs(_q1.w), 0, 1));
      this.quaternion.premultiply(_q2.identity().slerp(_q1, damp(5, dt))).normalize();
      this.angularVelocity.multiplyScalar(Math.exp(-10 * dt));
      if (angle < 0.03 && this.velocity.length() < 0.15) {
        this.resting = true;
        this.velocity.set(0, 0, 0);
        this.angularVelocity.set(0, 0, 0);
      }
    }
  }

  /** Write the pose to the object: the centre of mass stays at `position`. */
  sync() {
    const offset = _v1.copy(this.com).multiply(this.object.scale).applyQuaternion(this.quaternion);
    this.object.quaternion.copy(this.quaternion);
    this.object.position.copy(this.position).sub(offset);
  }

  dispose() {}
}

// =========================================================================================================
// Particles — sparks, flames and smoke, in two pooled point clouds (glowing and ordinary)
// =========================================================================================================
class ParticlePool {
  constructor(scene, capacity, additive) {
    this.capacity = capacity;
    this.next = 0;
    this.items = Array.from({ length: capacity }, () => ({
      age: 1, life: 0, p: new THREE.Vector3(), v: new THREE.Vector3(), size: 0, grow: 0, drag: 0, rise: 0,
      c0: new THREE.Color(), c1: new THREE.Color(), alpha: 1,
    }));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(capacity), 1).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(capacity), 1).setUsage(THREE.DynamicDrawUsage));
    this.material = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.fog, { uScale: { value: 600 }, uBrightness: { value: 1 } }]),
      vertexShader: /* glsl */ `
        attribute vec3 aColor; attribute float aAlpha; attribute float aSize;
        uniform float uScale;
        varying vec3 vColor; varying float vAlpha;
        #include <fog_pars_vertex>
        void main() {
          vColor = aColor; vAlpha = aAlpha;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = aSize * uScale / max(-mvPosition.z, 0.1);
          gl_Position = projectionMatrix * mvPosition;
          #include <fog_vertex>
        }`,
      fragmentShader: /* glsl */ `
        uniform float uBrightness;
        varying vec3 vColor; varying float vAlpha;
        #include <fog_pars_fragment>
        void main() {
          float r = length(gl_PointCoord - 0.5) * 2.0;
          float soft = smoothstep(1.0, ${additive ? '0.0' : '0.35'}, r);
          if (soft <= 0.0) discard;
          gl_FragColor = vec4(vColor * ${additive ? '1.0' : 'uBrightness'}, vAlpha * soft);
          #include <fog_fragment>
        }`,
      transparent: true,
      depthWrite: false,
      blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      fog: true,
    });
    this.points = new THREE.Points(geometry, this.material);
    this.points.frustumCulled = false;
    this.points.renderOrder = additive ? 3 : 2;
    this.geometry = geometry;
    scene.add(this.points);
  }

  spawn(position, velocity, { life = 1, size = 0.5, grow = 0, color = 0xffffff, colorEnd = color, alpha = 1, drag = 0, rise = 0 } = {}) {
    const item = this.items[this.next];
    this.next = (this.next + 1) % this.capacity;          // when all are busy, the oldest is reused
    this.active = true;
    item.p.copy(position);
    item.v.copy(velocity);
    item.age = 0;
    item.life = life;
    item.size = size;
    item.grow = grow;
    item.drag = drag;
    item.rise = rise;
    item.alpha = alpha;
    item.c0.set(color);
    item.c1.set(colorEnd);
  }

  update(dt, windAt) {
    if (!this.active) return;                              // nothing alive: no work, no upload
    const a = this.geometry.attributes;
    let alive = 0;
    for (let i = 0; i < this.capacity; i++) {
      const it = this.items[i];
      if (it.age >= it.life) { a.aSize.array[i] = 0; a.aAlpha.array[i] = 0; continue; }
      alive++;
      it.age += dt;
      const t = Math.min(it.age / it.life, 1);
      const wind = windAt(it.p, _v1);
      const follow = damp(it.drag, dt);
      it.v.x += (wind.x - it.v.x) * follow;
      it.v.z += (wind.z - it.v.z) * follow;
      it.v.y += (wind.y + it.rise - it.v.y) * follow;
      it.p.addScaledVector(it.v, dt);
      a.position.array[i * 3] = it.p.x;
      a.position.array[i * 3 + 1] = it.p.y;
      a.position.array[i * 3 + 2] = it.p.z;
      _color.copy(it.c0).lerp(it.c1, t);
      a.aColor.array[i * 3] = _color.r;
      a.aColor.array[i * 3 + 1] = _color.g;
      a.aColor.array[i * 3 + 2] = _color.b;
      a.aSize.array[i] = it.size + it.grow * t;
      a.aAlpha.array[i] = it.alpha * smoothstep(0, 0.08, t) * (1 - smoothstep(0.35, 1, t));
    }
    for (const name of ['position', 'aColor', 'aAlpha', 'aSize']) a[name].needsUpdate = true;
    this.active = alive > 0;                               // this pass hid the last ones
  }

  clear() { for (const it of this.items) it.age = it.life = 0; this.active = true; }
  dispose() { this.points.removeFromParent(); this.geometry.dispose(); this.material.dispose(); }
}
const _color = new THREE.Color();

// =========================================================================================================
// The parachute: a round canopy of coloured gores with a vent at the top, and its suspension lines
// =========================================================================================================
/**
 * Builds the default parachute. Its origin is where the lines meet the harness (the pilot's shoulders);
 * the canopy sits `lineLength` above it, so the group can be placed at the harness point and turned with the
 * pilot. You can pass your own (`parachute.create`); it only needs `group`, and optionally
 * `setInflation(0…1, time)` and `setCollapse(0…1)`.
 */
export function createDefaultParachute({ radius = 3.6, lineLength = 5.6, gores = 24, colors = [0xf4f1ea, 0xff6a1a] } = {}) {
  const group = new THREE.Group();
  const canopy = new THREE.Group();                         // scaled while it opens
  group.add(canopy);

  // The dome: gores from the vent to the skirt, each bulging out a little between its seams
  const rings = 10, perGore = 4, around = gores * perGore;
  const positions = [], colorsAttr = [], index = [];
  const colorA = new THREE.Color(colors[0]), colorB = new THREE.Color(colors[1]);
  const vent = 0.08, skirt = 1.12;                          // polar angles of the vent and the skirt (radians)
  for (let r = 0; r <= rings; r++) {
    const polar = vent + (skirt - vent) * (r / rings);
    for (let k = 0; k <= around; k++) {
      const azimuth = (k / around) * Math.PI * 2;
      const inGore = (k % perGore) / perGore;
      const bulge = 1 + 0.045 * Math.sin(Math.PI * inGore) * (r / rings);
      const rr = radius * Math.sin(polar) * bulge;
      positions.push(Math.cos(azimuth) * rr, radius * Math.cos(polar) - radius * Math.cos(skirt), Math.sin(azimuth) * rr);
      const c = Math.floor(k / perGore) % 2 === 0 || k === around ? colorA : colorB;
      colorsAttr.push(c.r, c.g, c.b);
    }
  }
  for (let r = 0; r < rings; r++) {
    for (let k = 0; k < around; k++) {
      const a = r * (around + 1) + k, b = a + 1, c = a + around + 1, d = c + 1;
      index.push(a, c, b, b, c, d);
    }
  }
  const dome = new THREE.BufferGeometry();
  dome.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  dome.setAttribute('color', new THREE.Float32BufferAttribute(colorsAttr, 3));
  dome.setIndex(index);
  dome.computeVertexNormals();
  const cloth = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, side: THREE.DoubleSide });
  const domeMesh = new THREE.Mesh(dome, cloth);          // its skirt is at y = 0, the vent on top
  canopy.add(domeMesh);

  // Suspension lines from every seam at the skirt down to the two risers on the shoulders
  const skirtRadius = radius * Math.sin(skirt);
  const lineGeometry = new THREE.BufferGeometry();
  const linePositions = new Float32Array(gores * 2 * 3);
  lineGeometry.setAttribute('position', new THREE.BufferAttribute(linePositions, 3).setUsage(THREE.DynamicDrawUsage));
  const lines = new THREE.LineSegments(lineGeometry, new THREE.LineBasicMaterial({ color: 0x2a2a2a, transparent: true, opacity: 0.75 }));
  lines.frustumCulled = false;
  group.add(lines);

  let inflation = 0, collapse = 0;
  const layout = (time = 0) => {
    // While it opens it is a long thin streamer that blossoms out; open, it "breathes" a little
    const open = easeOutBack(smoothstep(0.15, 1, inflation));
    const breathe = inflation >= 1 ? 1 + 0.025 * Math.sin(time * 2.6) : 1;
    const width = THREE.MathUtils.lerp(0.06, 1, open) * breathe * (1 - 0.2 * collapse);
    const stretch = THREE.MathUtils.lerp(2.6, 1, smoothstep(0.1, 0.8, inflation)) * (1 - 0.93 * collapse);
    const reach = Math.max(smoothstep(0, 0.3, inflation), 0.05) * (1 - 0.98 * collapse);   // how far out the lines are
    const skirtY = lineLength * reach;
    canopy.position.y = skirtY;
    canopy.scale.set(width, stretch, width);
    for (let g = 0; g < gores; g++) {
      const azimuth = (g / gores) * Math.PI * 2;
      const side = Math.cos(azimuth) >= 0 ? 1 : -1;
      linePositions.set([side * 0.2, 0, 0, Math.cos(azimuth) * skirtRadius * width, skirtY, Math.sin(azimuth) * skirtRadius * width], g * 6);
    }
    lineGeometry.attributes.position.needsUpdate = true;
    lines.visible = inflation > 0.02 && collapse < 0.85;
  };
  layout();

  return {
    group, canopy, dome: domeMesh, lines, radius, lineLength,
    materials: [cloth, lines.material],
    setInflation(value, time) { inflation = clamp(value, 0, 1); layout(time); },
    setCollapse(value, time) { collapse = clamp(value, 0, 1); layout(time); },
    dispose() { dome.dispose(); lineGeometry.dispose(); cloth.dispose(); lines.material.dispose(); },
  };
}

// =========================================================================================================
// HelicopterEjectionSystem
// =========================================================================================================
export class HelicopterEjectionSystem {
  /**
   * @param {object} o
   * @param {THREE.Scene} o.scene
   * @param {THREE.Object3D} o.helicopter                 the airframe Group (direct child of the scene)
   * @param {THREE.Camera} [o.camera]                     render camera (also used for particle sizes)
   * @param {boolean} [o.controlCamera=true]              write the chase camera into `camera`; if false, read
   *                                                      `cameraPosition` / `cameraQuaternion` yourself
   * @param {THREE.WebGLRenderer} [o.renderer]            for particle sizes and `precompile()`
   * @param {THREE.Object3D} [o.rotor]                    main rotor head (spins about its local +Y)
   * @param {Array<THREE.Object3D|{object,hub?,omega?}>} [o.rotorBlades]
   * @param {THREE.Object3D|THREE.Object3D[]} [o.canopy]
   * @param {Array<{seat:THREE.Object3D, pilot?:THREE.Object3D, side?:number}>} o.pilotSeats
   * @param {number|function():number} [o.rotorOmega=0]  rotor speed, rad/s about +Y (sign = direction)
   * @param {function():THREE.Vector3} [o.helicopterVelocity]  airframe velocity in the world, m/s
   * @param {function(number,number):number} [o.groundHeight]  terrain height at (x, z); default flat y = 0
   * @param {function(THREE.Vector3,THREE.Vector3):THREE.Vector3} [o.wind]  air velocity at a point (writes `out`)
   * @param {function():{x:number,y:number}} [o.input]    parachute steering: x −1 left … +1 right, y −1 brake … +1 fast.
   *                                                      Default: its own WASD / arrow-key listener.
   * @param {function(string, object)} [o.onEvent]        'trigger' 'rotorJettison' 'canopyJettison' 'extraction'
   *                                                      'parachute' 'seatSeparation' 'landed' 'groundImpact'
   *                                                      'airframeCrash' 'complete'
   * @param {function(THREE.Object3D, object):KinematicBody} [o.bodyFactory]  physics-engine hook
   * @param {number} [o.minSafeAltitude=0]               a fixed floor (m above ground): below it the parachute has no
   *                                                      time to open. The physics already judges height, attitude and
   *                                                      sink rate on top of this (see predict()).
   */
  constructor(o) {
    if (!o?.scene || !o.helicopter || !o.pilotSeats?.length) throw new Error('HelicopterEjectionSystem needs scene, helicopter and pilotSeats');
    this.scene = o.scene;
    this.helicopter = o.helicopter;
    this.camera = o.camera ?? null;
    this.controlCamera = o.controlCamera ?? true;
    this.cameraEnabled = true;                       // turn the chase camera off for a while (e.g. a map view)
    this.renderer = o.renderer ?? null;
    this.rotor = o.rotor ?? null;
    this.blades = (o.rotorBlades ?? []).map((b) => (b.isObject3D ? { object: b } : { ...b }));
    this.canopyParts = [o.canopy ?? []].flat().filter(Boolean);
    this.seats = o.pilotSeats.map((s, i) => ({ seat: s.seat ?? s, pilot: s.pilot ?? null, side: s.side, index: i }));
    this.rotorOmega = o.rotorOmega ?? 0;
    this.helicopterVelocity = o.helicopterVelocity ?? (() => _zero);
    this.groundHeight = o.groundHeight ?? (() => 0);
    this.windFn = o.wind ?? null;
    this.onEvent = o.onEvent ?? (() => {});
    this.bodyFactory = o.bodyFactory ?? ((object, params) => new KinematicBody(object, params));
    this.controlledSeat = o.controlledSeat ?? 0;    // whose parachute the input steers and the camera follows

    // ---- Tunable numbers (all SI units) ----
    this.timeline = { ...KA50_TIMELINE, ...o.timeline };
    this.gravity = o.gravity ?? 9.81;
    this.airDensity = o.airDensity ?? 1.225;
    this.minSafeAltitude = o.minSafeAltitude ?? 0;  // a hard floor (m above ground) on top of the physics
    this.blade = { mass: 45, dragArea: 0.9, kick: 9, tumble: 4, ...o.blade };
    this.canopyCharge = { mass: 18, dragArea: 1.1, up: 13, back: 5, out: 5, tumble: 7, ...o.canopyCharge };
    this.rocket = {
      acceleration: 100,                             // m/s² while it burns (about 10 g)
      burnTime: 0.35,
      direction: new THREE.Vector3(0, 1, 0.18),      // in the helicopter's frame: up and a little back
      divergence: THREE.MathUtils.degToRad(15),      // seats lean apart, left seat left and right seat right
      seatMass: 120, seatDragArea: 0.75,
      ...o.rocket,
    };
    this.rocket.direction = this.rocket.direction.clone().normalize();
    this.chute = {
      inflateTime: 1.25,                             // from leaving the pack to fully open
      sinkRate: 5.5,                                 // steady descent, m/s
      glideSpeed: 2.5, fastGlide: 5.0, brakeGlide: 0.6, brakeSink: 3.6,
      turnRate: 0.75,                                // rad/s at full steering
      response: 2.4,                                 // how fast an open canopy settles to its glide (1/s)
      pilotMass: 95, pilotDragArea: 0.6,
      harnessHeight: 0.42,                           // risers meet this far above the pilot's centre
      safeLanding: 6.5,                              // sink rate (m/s) above which a landing counts as hard
      lethalSpeed: 13,                               // total speed (m/s) at touchdown that kills
      openEnough: 0.6,                               // inflation needed to survive hitting the ground
      create: (params) => createDefaultParachute(params),
      size: {},                                      // passed to `create`
      ...o.parachute,
    };
    this.airframeCrash = {
      dragArea: 4, pitchTorque: -0.55, yawTorque: 1.4, rollTorque: 0.6, crashSpeed: 4, smokeTime: 25,
      ...o.airframeCrash,
    };
    this.cameraRig = {
      distance: 13, height: 3.5, lookUp: 1.2, chuteLookUp: 3.2, transition: 1.3, shake: 0.22, follow: 3,
      ...o.cameraRig,
    };
    this.flashLightEnabled = o.flashLight ?? true;
    this.flashIntensity = o.flashIntensity ?? 600;   // candela per unit of flash (a rotor charge is about 1)

    // ---- Effects created up front, so nothing compiles mid-sequence ----
    this.glow = new ParticlePool(this.scene, o.glowParticles ?? 600, true);
    this.smoke = new ParticlePool(this.scene, o.smokeParticles ?? 900, false);
    this.light = null;
    if (this.flashLightEnabled) {
      // Always present (intensity 0 when idle): adding/removing lights later would recompile every shader
      this.light = new THREE.PointLight(0xffb060, 0, 90, 2);
      this.scene.add(this.light);
    }
    this.chutes = this.seats.map(() => {
      const c = this.chute.create({ ...this.chute.size });
      c.group.visible = false;
      this.scene.add(c.group);
      return c;
    });

    // ---- Keyboard steering when no input function is given ----
    this.input = o.input ?? null;
    this.keys = new Set();
    if (!this.input && typeof window !== 'undefined') {
      this._down = (e) => this.keys.add(e.code);
      this._up = (e) => this.keys.delete(e.code);
      window.addEventListener('keydown', this._down);
      window.addEventListener('keyup', this._up);
      this.input = () => ({
        x: (this.keys.has('KeyD') || this.keys.has('ArrowRight') ? 1 : 0) - (this.keys.has('KeyA') || this.keys.has('ArrowLeft') ? 1 : 0),
        y: (this.keys.has('KeyW') || this.keys.has('ArrowUp') ? 1 : 0) - (this.keys.has('KeyS') || this.keys.has('ArrowDown') ? 1 : 0),
      });
    }

    // Public camera pose (always kept up to date while the system is active)
    this.cameraPosition = new THREE.Vector3();
    this.cameraQuaternion = new THREE.Quaternion();
    this.mountPosition = new THREE.Vector3();        // the view riding on the airframe / seat, before blending and shake
    this.mountQuaternion = new THREE.Quaternion();
    this.env = { gravity: this.gravity, airDensity: this.airDensity, groundHeight: this.groundHeight, windAt: (p, out) => this.windAt(p, out) };
    this.envFree = { ...this.env, groundHeight: () => -Infinity };   // for bodies whose ground contact is judged separately
    this.#remember();
    this.reset();
  }

  // ---------------------------------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------------------------------
  /** true from the moment the handle is pulled until reset(): the system moves the airframe */
  get ownsAirframe() { return this.used; }
  /** true while it is moving the camera (or computing the pose for you to use) */
  get controlsCamera() { return this.used && this.cameraEnabled && this.state !== 'complete'; }
  /** the person the camera follows: their centre in the world (or null) */
  get pilotPosition() { const r = this.runs[this.controlledSeat]; return r ? (r.pilotBody ?? r.seatBody)?.position ?? null : null; }

  windAt(position, out) {
    return this.windFn ? this.windFn(position, out) : out.set(0, 0, 0);
  }

  /** Put every part back where it was and unlock the handle (for restarting a game). */
  reset() {
    this.used = false;
    this.state = 'ready';
    this.time = 0;
    this.shake = 0;
    this.flash = 0;
    this.stagesDone = new Set();
    this.bodies?.forEach((b) => b.dispose?.());
    this.bodies = [];
    this.airframe = null;
    this.runs = [];
    this.smokeSources = [];
    for (const record of this.memory ?? []) {
      record.parent.add(record.object);
      record.object.position.copy(record.position);
      record.object.quaternion.copy(record.quaternion);
      record.object.scale.copy(record.scale);
      record.object.visible = record.visible;
    }
    this.chutes?.forEach((c) => { c.group.visible = false; c.setInflation(0, 0); c.setCollapse(0, 0); });
    this.glow?.clear();
    this.smoke?.clear();
    if (this.light) this.light.intensity = 0;
    this.mount = null;
    this.complete = false;
  }

  /** Where everything starts, so reset() can put it back */
  #remember() {
    const objects = [this.helicopter, ...this.blades.map((b) => b.object), ...this.canopyParts, ...this.seats.flatMap((s) => [s.seat, s.pilot].filter(Boolean))];
    this.memory = objects.map((object) => ({
      object, parent: object.parent, visible: object.visible,
      position: object.position.clone(), quaternion: object.quaternion.clone(), scale: object.scale.clone(),
    }));
  }

  /**
   * Is it safe to eject right now? Flies the seat's path forward in time with the same equations update()
   * uses (rocket, drag, parachute opening, no steering) and reports whether the parachute opens before the
   * ground arrives. The minimum safe height isn't one number: it depends on attitude and sink rate, which is
   * exactly what this accounts for. `minSafeAltitude` adds a fixed floor on top.
   * @returns {{safe:boolean, reason:string, altitude:number, apex:number, touchdownSpeed:number}}
   */
  predict() {
    const s = this.seats[this.controlledSeat];
    this.helicopter.updateWorldMatrix(true, true);
    const start = localBounds(s.seat, _bounds).getCenter(new THREE.Vector3()).applyMatrix4(s.seat.matrixWorld);
    const altitude = start.y - this.groundHeight(start.x, start.z);
    const heliAgl = this.helicopter.position.y - this.groundHeight(this.helicopter.position.x, this.helicopter.position.z);
    const p = start.clone(), v = this.helicopterVelocity().clone();
    const thrust = this.#thrustDirection(s, new THREE.Vector3());
    const { extraction, parachute } = this.timeline;
    const dt = 1 / 60;
    // until the rocket fires the seat drops with the airframe, which has just lost its rotor (unless it's parked)
    if (heliAgl > 0.3 || v.length() > 1.5) {
      for (let t = 0; t < extraction; t += dt) { v.y -= this.gravity * dt; p.addScaledVector(v, dt); }
    }
    let apex = p.y, inflation = 0, t = extraction, result = null;
    for (let i = 0; i < 60 * 20 && !result; i++, t += dt) {
      const burning = t - extraction < this.rocket.burnTime;
      if (t >= parachute) inflation = Math.min(1, inflation + dt / this.chute.inflateTime);
      const mass = inflation > 0 ? this.chute.pilotMass : this.rocket.seatMass;
      const area = inflation > 0 ? this.chute.pilotDragArea : this.rocket.seatDragArea;
      const acc = _v2.set(0, -this.gravity, 0);
      if (burning) acc.addScaledVector(thrust, this.rocket.acceleration);
      const air = _v3.copy(v).sub(this.windAt(p, _v4));
      acc.addScaledVector(air, (-0.5 * this.airDensity * area * air.length()) / mass);
      const k = Math.pow(inflation, 1.5);
      if (k > 0) {
        const target = _v4.set(0, -this.chute.sinkRate, 0);
        acc.multiplyScalar(1 - k).addScaledVector(target.sub(air), this.chute.response * k * 2.2);
      }
      v.addScaledVector(acc, dt);
      p.addScaledVector(v, dt);
      apex = Math.max(apex, p.y);
      if (p.y - 0.9 <= this.groundHeight(p.x, p.z)) {
        const speed = v.length();
        const ok = inflation >= this.chute.openEnough && speed < this.chute.lethalSpeed;
        result = { safe: ok, reason: ok ? 'ok' : 'impact', touchdownSpeed: speed };
      }
    }
    result ??= { safe: true, reason: 'ok', touchdownSpeed: this.chute.sinkRate };
    if (heliAgl < this.minSafeAltitude) Object.assign(result, { safe: false, reason: 'belowMinimum' });
    return { ...result, altitude, apex: apex - this.groundHeight(p.x, p.z) };
  }

  /**
   * Pull the handle. One use only: it returns false (and does nothing) if it has already fired.
   * @param {{position:THREE.Vector3, quaternion:THREE.Quaternion}} [cameraPose] where the view starts from
   *   (default: the camera's own pose) — normally the cockpit
   */
  trigger(cameraPose) {
    if (this.used) return false;
    this.used = true;
    this.state = 'ejecting';
    this.time = 0;
    const prediction = this.predict();
    this.unsafe = !prediction.safe;
    this.belowMinimum = prediction.reason === 'belowMinimum';   // under the fixed floor: no time for the parachute
    this.helicopter.updateWorldMatrix(true, true);
    this.runs = this.seats.map((s, i) => ({
      entry: s, chute: this.chutes[i], seatBody: null, pilotBody: null, state: 'seated',
      inflation: 0, collapse: 0, heading: 0, bank: 0, landedAt: 0, outcome: null, glideJitter: (i - 0.5) * 0.15,
    }));
    // The view starts where it was (normally the pilot's eyes), riding along with the airframe
    if (cameraPose) { this.cameraPosition.copy(cameraPose.position); this.cameraQuaternion.copy(cameraPose.quaternion); }
    else if (this.camera) { this.camera.getWorldPosition(this.cameraPosition); this.camera.getWorldQuaternion(this.cameraQuaternion); }
    else { this.helicopter.getWorldPosition(this.cameraPosition).y += 2; this.helicopter.getWorldQuaternion(this.cameraQuaternion); }
    this.mountPosition.copy(this.cameraPosition);
    this.mountQuaternion.copy(this.cameraQuaternion);
    this.startYaw = this.#yawOf(this.helicopter.quaternion);
    this.chaseYaw = this.startYaw;
    this.#mountCamera(this.helicopter);
    this.chasePosition = null;
    this.onEvent('trigger', { prediction });
    this.update(0);                                   // T+0 happens right now
    return true;
  }

  // ---------------------------------------------------------------------------------------------------
  // The frame update
  // ---------------------------------------------------------------------------------------------------
  update(dt) {
    dt = Math.min(Math.max(dt, 0), 0.1);
    if (this.used) {
      // small sub-steps keep the rocket and bounces stable at any frame rate
      const steps = Math.max(1, Math.ceil(dt / (1 / 120)));
      for (let i = 0; i < steps; i++) this.#step(dt / steps);
      this.#updateCamera(dt);
    }
    this.#updateEffects(dt);
  }

  #step(dt) {
    this.time += dt;
    const t = this.time, T = this.timeline;
    if (!this.stagesDone.has('rotor') && t >= T.rotorJettison) { this.stagesDone.add('rotor'); this.#jettisonRotor(); }
    if (!this.stagesDone.has('canopy') && t >= T.canopyJettison) { this.stagesDone.add('canopy'); this.#jettisonCanopy(); }
    if (!this.stagesDone.has('extraction') && t >= T.extraction) { this.stagesDone.add('extraction'); this.#fireRockets(); }
    if (!this.stagesDone.has('parachute') && t >= T.parachute) { this.stagesDone.add('parachute'); this.#deployParachutes(); }

    this.#stepAirframe(dt);
    for (const run of this.runs) this.#stepSeat(run, dt);
    for (const body of this.bodies) if (body !== this.airframe && !body.special) body.step(dt, this.env);

    // all over once everyone is down
    if (this.state !== 'complete' && this.runs.length && this.runs.every((r) => r.outcome && t - r.landedAt > 1.4)) {
      this.state = 'complete';
      const run = this.runs[this.controlledSeat];
      this.onEvent('complete', { outcome: run.outcome, position: (run.pilotBody ?? run.seatBody).position.clone(), heading: run.heading });
    }
  }

  // ---- T+0: rotor blades -------------------------------------------------------------------------------
  #jettisonRotor() {
    const heliVelocity = this.helicopterVelocity();
    let hubWorld = null;
    for (const b of this.blades) {
      const hub = b.hub ?? this.rotor;
      const omegaSource = b.omega ?? this.rotorOmega;
      const omega = typeof omegaSource === 'function' ? omegaSource() : omegaSource;
      const object = b.object;
      this.scene.attach(object);                    // keeps its world transform, now a child of the scene
      const body = this.bodyFactory(object, { mass: this.blade.mass, dragArea: this.blade.dragArea, angularDamping: 0.25, restitution: 0.15 });
      // v = ω × r, with ω along the hub's axis and r from the hub to the blade's centre of mass
      const centre = hub ? hub.getWorldPosition(_v1) : body.position;
      hubWorld ??= centre.clone();
      const axis = hub ? _v2.copy(UP).applyQuaternion(hub.getWorldQuaternion(_q1)) : _v2.copy(UP);
      const omegaVec = axis.clone().multiplyScalar(omega);
      const r = _v3.copy(body.position).sub(centre);
      body.velocity.copy(heliVelocity).add(_v4.crossVectors(omegaVec, r));
      const radial = r.clone().projectOnPlane(axis).normalize();
      body.velocity.addScaledVector(radial, this.blade.kick).addScaledVector(axis, this.blade.kick * 0.25);
      // it keeps spinning as it did on the rotor, and starts to tumble
      body.angularVelocity.copy(omegaVec).add(_v4.set(rand(-1, 1), rand(-1, 1), rand(-1, 1)).multiplyScalar(this.blade.tumble));
      this.bodies.push(body);
    }
    if (hubWorld || this.rotor) {
      const at = hubWorld ?? this.rotor.getWorldPosition(new THREE.Vector3());
      this.#explosion(at, 1, heliVelocity);
    }
    this.shake = Math.max(this.shake, 0.35);
    this.onEvent('rotorJettison', { blades: this.blades.map((b) => b.object), position: (hubWorld ?? this.helicopter.position).clone() });
  }

  // ---- T+0.15: canopy ----------------------------------------------------------------------------------
  #airframeVelocity() { return this.airframe?.velocity ?? this.helicopterVelocity(); }

  #jettisonCanopy() {
    const heliVelocity = this.#airframeVelocity();
    const heliQuat = this.helicopter.getWorldQuaternion(new THREE.Quaternion());
    const heliPos = this.helicopter.getWorldPosition(new THREE.Vector3());
    const up = _v1.copy(UP).applyQuaternion(heliQuat).clone(), back = new THREE.Vector3(0, 0, 1).applyQuaternion(heliQuat);
    for (const part of this.canopyParts) {
      this.scene.attach(part);
      const body = this.bodyFactory(part, { mass: this.canopyCharge.mass, dragArea: this.canopyCharge.dragArea, angularDamping: 0.6 });
      const outward = body.position.clone().sub(heliPos).projectOnVector(_v2.set(1, 0, 0).applyQuaternion(heliQuat));
      outward.length() > 0.15 ? outward.normalize() : outward.set(0, 0, 0);
      body.velocity.copy(heliVelocity).addScaledVector(up, this.canopyCharge.up).addScaledVector(back, this.canopyCharge.back)
        .addScaledVector(outward, this.canopyCharge.out);
      body.angularVelocity.set(rand(-1, 1), rand(-1, 1), rand(-1, 1)).multiplyScalar(this.canopyCharge.tumble);
      this.bodies.push(body);
      this.#explosion(body.position, 0.45, heliVelocity);
    }
    this.shake = Math.max(this.shake, 0.3);
    this.onEvent('canopyJettison', { parts: this.canopyParts });
  }

  // ---- T+0.30: rockets ---------------------------------------------------------------------------------
  #thrustDirection(s, out) {
    // the helicopter's "up and slightly back", leaned out to the seat's own side
    const quat = this.helicopter.getWorldQuaternion(_q2);
    const side = s.side ?? this.#seatSide(s);
    out.copy(this.rocket.direction).applyAxisAngle(_v4.set(0, 0, 1), -side * this.rocket.divergence);
    return out.applyQuaternion(quat).normalize();
  }

  #seatSide(s) {
    const local = localBounds(s.seat, _bounds).getCenter(_v3).applyMatrix4(s.seat.matrixWorld);
    this.helicopter.worldToLocal(local);
    return Math.abs(local.x) < 0.05 ? 0 : Math.sign(local.x);
  }

  #fireRockets() {
    const heliVelocity = this.#airframeVelocity();
    for (const run of this.runs) {
      const s = run.entry;
      const thrust = this.#thrustDirection(s, new THREE.Vector3());
      this.scene.attach(s.seat);
      const body = this.bodyFactory(s.seat, { mass: this.rocket.seatMass, dragArea: this.rocket.seatDragArea, angularDamping: 0.8, settle: false });
      body.special = true;                          // moved by #stepSeat, not the generic loop
      body.velocity.copy(heliVelocity);
      // a slight backward somersault from the rails, as the rocket leaves
      body.angularVelocity.set(0.5, 0, 0).applyQuaternion(body.quaternion).add(_v1.set(0, rand(-0.2, 0.2), 0));
      run.thrustLocal = thrust.clone().applyQuaternion(body.quaternion.clone().invert());   // fixed to the seat
      run.seatBody = body;
      run.state = 'rocket';
      run.burn = 0;
      this.bodies.push(body);
    }
    // the camera rides out with the seat if it was in the cockpit
    const run = this.runs[this.controlledSeat];
    if (run.seatBody && this.cameraPosition.distanceTo(run.seatBody.position) < 2.5) this.#mountCamera(run.entry.seat);
    this.shake = Math.max(this.shake, 0.6);
    this.onEvent('extraction', { seats: this.runs.map((r) => r.entry.seat) });
  }

  // ---- T+1.20: parachutes ------------------------------------------------------------------------------
  #deployParachutes() {
    if (this.belowMinimum) return;                  // too low: they hit the ground still falling
    const opened = [];
    for (const run of this.runs) {
      if (run.outcome) continue;                    // already on the ground
      opened.push(run.entry.pilot ?? run.entry.seat);
      const s = run.entry;
      let pilotBody = run.seatBody;
      if (s.pilot) {
        // the pilot leaves the seat: the seat falls away on its own
        this.scene.attach(s.pilot);
        pilotBody = this.bodyFactory(s.pilot, { mass: this.chute.pilotMass, dragArea: this.chute.pilotDragArea, angularDamping: 1.5, settle: false });
        pilotBody.special = true;
        pilotBody.velocity.copy(run.seatBody.velocity);
        pilotBody.angularVelocity.copy(run.seatBody.angularVelocity).multiplyScalar(0.3);
        const seat = run.seatBody;
        seat.special = false;
        seat.settle = true;
        seat.refreshBounds?.();
        seat.applyImpulse(_v1.set(rand(-1, 1), -1.5, 2).applyQuaternion(seat.quaternion).multiplyScalar(seat.mass * 1.5));
        seat.angularVelocity.add(_v1.set(rand(-2, 2), rand(-2, 2), rand(-2, 2)));
        this.bodies.push(pilotBody);
        if (this.mount === s.seat) this.#mountCamera(s.pilot);
        this.onEvent('seatSeparation', { seat: s.seat, pilot: s.pilot });
      }
      run.pilotBody = pilotBody;
      run.state = 'parachute';
      run.inflation = 0.001;
      run.heading = this.#yawOf(pilotBody.quaternion);
      run.chute.group.visible = true;
      run.chute.setInflation(0, this.time);
    }
    if (!opened.length) return;
    this.state = 'parachute';
    this.onEvent('parachute', { pilots: opened });
  }

  // ---- Each seat / pilot ---------------------------------------------------------------------------------
  #stepSeat(run, dt) {
    if (run.state === 'seated' || run.outcome === 'landed' || run.outcome === 'impact') {
      if (run.state === 'impact') this.#stepImpact(run, dt);
      if (run.outcome === 'landed') this.#stepLanded(run, dt);
      return;
    }
    const body = run.pilotBody ?? run.seatBody;
    if (run.state === 'rocket') {
      run.burn += dt;
      const burning = run.burn < this.rocket.burnTime;
      if (burning) {
        const thrust = _v1.copy(run.thrustLocal).applyQuaternion(body.quaternion);
        body.applyForce(thrust.multiplyScalar(this.rocket.acceleration * body.mass));
        this.#rocketExhaust(run, thrust.normalize(), dt);
      }
      body.step(dt, this.envFree);
      if (this.#checkGround(run, body)) return;
      if (!burning && run.burn > this.rocket.burnTime + 0.05) run.state = 'freefall';
      return;
    }
    if (run.state === 'freefall') {
      body.step(dt, this.envFree);
      this.#checkGround(run, body);
      return;
    }
    if (run.state === 'parachute') {
      // Opening: the canopy streams out and blossoms; drag grows with the open area
      run.inflation = Math.min(1, run.inflation + dt / this.chute.inflateTime);
      const k = Math.pow(run.inflation, 1.5);
      const controlled = run.entry.index === this.controlledSeat;
      const input = controlled && run.inflation > 0.5 ? this.input() : { x: 0, y: 0 };
      const steer = clamp(input.x ?? 0, -1, 1), speed = clamp(input.y ?? 0, -1, 1);
      run.heading -= steer * this.chute.turnRate * k * dt;
      run.bank += (steer * 0.35 - run.bank) * damp(3, dt);
      run.heading += run.glideJitter * 0.05 * dt;
      const glide = speed >= 0 ? THREE.MathUtils.lerp(this.chute.glideSpeed, this.chute.fastGlide, speed)
        : THREE.MathUtils.lerp(this.chute.glideSpeed, this.chute.brakeGlide, -speed);
      const sink = speed >= 0 ? this.chute.sinkRate + speed * 0.6 : THREE.MathUtils.lerp(this.chute.sinkRate, this.chute.brakeSink, -speed);
      // The "damped glide": the speed through the air eases toward the canopy's steady glide; before it is open,
      // gravity and the body's own drag still rule (blended by how open it is)
      const wind = this.windAt(body.position, _v2);
      const air = _v3.copy(body.velocity).sub(wind);
      const target = _v4.set(-Math.sin(run.heading) * glide, -sink, -Math.cos(run.heading) * glide);
      const free = _v1.set(0, -this.gravity, 0).addScaledVector(air, (-0.5 * this.airDensity * body.dragArea * air.length()) / body.mass);
      body.velocity.addScaledVector(free, (1 - k) * dt);
      body.velocity.addScaledVector(target.sub(air), k * damp(this.chute.response * 2.2, dt));
      body.position.addScaledVector(body.velocity, dt);
      // Hang upright under the canopy, facing the way it flies, swinging a little in turns
      _q1.setFromEuler(_euler.set(-speed * 0.12 * k + Math.sin(this.time * 1.7 + run.entry.index) * 0.04 * k, run.heading, run.bank * 0.8, 'YXZ'));
      body.quaternion.slerp(_q1, damp(1.2 + 4 * k, dt));
      body.angularVelocity.multiplyScalar(Math.exp(-6 * dt));
      body.refreshBounds?.();
      body.sync();
      this.#placeChute(run, body);
      this.#checkGround(run, body);
    }
  }

  #placeChute(run, body) {
    const g = run.chute.group;
    g.position.copy(body.position).addScaledVector(_v1.copy(UP).applyQuaternion(body.quaternion), this.chute.harnessHeight);
    g.quaternion.setFromEuler(_euler.set(0, run.heading, -run.bank * 0.5, 'YXZ'));
    run.chute.setInflation(run.inflation, this.time);
  }

  /** Touching the ground: a landing if the canopy was open and the speed survivable, otherwise an impact */
  #checkGround(run, body) {
    const gap = body.groundGap(this.groundHeight);
    if (gap > 0) return false;
    body.position.y -= gap;
    const speed = body.velocity.length();
    const open = run.state === 'parachute' && run.inflation >= this.chute.openEnough;
    run.landedAt = this.time;
    const sink = Math.max(0, -body.velocity.y);
    if (open && speed < this.chute.lethalSpeed) {
      run.outcome = 'landed';
      run.state = 'landed';
      run.touchdownSpeed = speed;
      run.collapse = 0;
      run.windDir = _v1.copy(this.windAt(body.position, _v2)).setY(0);
      if (run.windDir.lengthSq() < 0.25) run.windDir.set(-Math.sin(run.heading), 0, -Math.cos(run.heading));
      run.windDir = run.windDir.clone().normalize();
      body.velocity.set(0, 0, 0);
      body.angularVelocity.set(0, 0, 0);
      this.onEvent('landed', { seat: run.entry.index, speed, sink, hard: sink > this.chute.safeLanding, position: body.position.clone() });
    } else {
      run.outcome = 'impact';
      run.state = 'impact';
      run.touchdownSpeed = speed;
      run.impactQuat = body.quaternion.clone();
      body.velocity.set(0, 0, 0);
      this.#dustBurst(body.position, 1.4);
      this.shake = Math.max(this.shake, 1.1);
      run.chute.group.visible = run.inflation > 0;
      this.onEvent('groundImpact', { seat: run.entry.index, speed, beforeParachute: !open, position: body.position.clone() });
    }
    body.sync();
    return true;
  }

  // A heavy fall: the body crumples onto its back and lies still
  #stepImpact(run, dt) {
    const body = run.pilotBody ?? run.seatBody;
    _q1.setFromEuler(_euler.set(-Math.PI / 2, run.heading || this.#yawOf(run.impactQuat), 0, 'YXZ'));
    body.quaternion.slerp(_q1, damp(7, dt));
    const gap = body.groundGap(this.groundHeight);
    body.position.y -= gap;
    body.sync();
    if (run.inflation > 0) {
      run.collapse = Math.min(1, run.collapse + dt / 0.8);
      run.chute.setCollapse(run.collapse, this.time);
      run.chute.group.position.y -= dt * 2;
    }
  }

  // Down safely: the canopy sags and settles downwind onto the ground
  #stepLanded(run, dt) {
    const body = run.pilotBody ?? run.seatBody;
    _q1.setFromEuler(_euler.set(0, run.heading, 0, 'YXZ'));
    body.quaternion.slerp(_q1, damp(5, dt));
    body.refreshBounds?.();
    body.position.y -= body.groundGap(this.groundHeight);
    body.sync();
    run.collapse = Math.min(1, run.collapse + dt / 1.8);
    const c = run.chute, g = c.group, e = smoothstep(0, 1, run.collapse);
    c.setCollapse(e, this.time);
    // the canopy topples over downwind, then settles flat on the ground beyond the pilot
    const harness = _v1.copy(body.position).addScaledVector(UP, this.chute.harnessHeight);
    const rest = _v3.copy(body.position).addScaledVector(run.windDir, (c.lineLength ?? 5.6) * 0.45 + (c.radius ?? 3.6) * 0.8);
    rest.y = this.groundHeight(rest.x, rest.z) + 0.04;
    g.position.lerpVectors(harness, rest, e);
    _q2.setFromAxisAngle(_v2.crossVectors(UP, run.windDir).normalize(), Math.sin(Math.PI * e) * 0.9);
    g.quaternion.copy(_q2).multiply(_q1.setFromEuler(_euler.set(0, run.heading, 0, 'YXZ')));
  }

  // ---- The empty airframe ---------------------------------------------------------------------------------
  #stepAirframe(dt) {
    if (!this.airframe) {
      // Taken over the instant the handle is pulled: the flight controls are dead
      if (!this.stagesDone.has('rotor')) return;
      const body = this.bodyFactory(this.helicopter, { mass: 1600, dragArea: this.airframeCrash.dragArea, angularDamping: 0.35, restitution: 0.1, friction: 1.2 });
      body.special = true;
      body.velocity.copy(this.helicopterVelocity());
      body.angularVelocity.set(rand(-0.15, 0.15), rand(-0.1, 0.1), rand(-0.15, 0.15));
      this.airframe = body;
      this.airframeState = body.groundGap(this.groundHeight) < 0.3 && body.velocity.length() < 1.5 ? 'parked' : 'falling';
      this.bodies.push(body);
    }
    const body = this.airframe;
    if (this.airframeState === 'falling') {
      // No lift. Nose-heavy, it pitches down; the tail rotor, still driven, spins it round; it rolls off
      const fade = Math.exp(-this.time / 6);
      const spin = _v1.set(this.airframeCrash.pitchTorque, this.airframeCrash.yawTorque * fade, this.airframeCrash.rollTorque * Math.sin(this.time * 0.9))
        .applyQuaternion(body.quaternion);
      body.angularVelocity.addScaledVector(spin, dt);
      body.step(dt, this.envFree);
      const gap = body.groundGap(this.groundHeight);
      if (gap <= 0) {
        const speed = body.velocity.length();
        body.position.y -= gap;
        this.airframeState = 'crashed';
        this.crashTime = this.time;
        body.settle = speed > this.airframeCrash.crashSpeed;   // a hard crash rolls it onto its side
        body.velocity.multiplyScalar(0.25);
        body.velocity.y = 0;
        body.angularVelocity.multiplyScalar(0.3);
        if (speed > this.airframeCrash.crashSpeed) {
          this.#explosion(body.position, 2.4, _zero, true);
          this.smokeSources.push({ body, until: this.time + this.airframeCrash.smokeTime, rate: 22, acc: 0 });
          this.shake = Math.max(this.shake, 0.5 * clamp(30 / this.cameraPosition.distanceTo(body.position), 0.2, 1));
        }
        this.onEvent('airframeCrash', { speed, exploded: speed > this.airframeCrash.crashSpeed, position: body.position.clone() });
        body.sync();
      }
    } else if (this.airframeState === 'crashed') {
      body.step(dt, this.env);                       // slides, tips onto its side and comes to rest
    }
  }

  // ---------------------------------------------------------------------------------------------------
  // Camera: from the cockpit to a chase view behind the pilot, with a kick on every charge
  // ---------------------------------------------------------------------------------------------------
  #mountCamera(object) {
    // remember the mounted view relative to `object`, so it rides along with it without a jump
    object.updateWorldMatrix(true, false);
    this.mount = object;
    this.mountMatrix = new THREE.Matrix4().compose(this.mountPosition, this.mountQuaternion, _v1.set(1, 1, 1))
      .premultiply(_m1.copy(object.matrixWorld).invert());
  }

  #updateCamera(dt) {
    const run = this.runs[this.controlledSeat];
    const body = run && (run.pilotBody ?? run.seatBody);
    // the mounted view: still where it was relative to the airframe / seat / pilot
    this.mount.updateWorldMatrix(true, false);
    _m1.multiplyMatrices(this.mount.matrixWorld, this.mountMatrix).decompose(this.mountPosition, this.mountQuaternion, _v2);
    const mountPos = this.mountPosition, mountQuat = this.mountQuaternion;

    // the chase view: behind and above whoever we follow, turning with their canopy
    const focus = body ? body.position.clone() : this.helicopter.position.clone();
    const chuteOpen = run ? smoothstep(0, 1, run.inflation) : 0;
    const wantYaw = run && run.state !== 'rocket' && run.state !== 'seated' && run.inflation > 0 ? run.heading : this.startYaw;
    this.chaseYaw += Math.atan2(Math.sin(wantYaw - this.chaseYaw), Math.cos(wantYaw - this.chaseYaw)) * damp(1.2, dt);
    const r = this.cameraRig;
    const distance = r.distance + chuteOpen * 3;
    const look = focus.clone().add(_v2.set(0, THREE.MathUtils.lerp(r.lookUp, r.chuteLookUp, chuteOpen), 0));
    const wanted = focus.clone().add(_v2.set(Math.sin(this.chaseYaw) * distance, r.height + chuteOpen * 1.5, Math.cos(this.chaseYaw) * distance));
    wanted.y = Math.max(wanted.y, this.groundHeight(wanted.x, wanted.z) + 1.2);
    if (!this.chasePosition) this.chasePosition = wanted.clone();
    else this.chasePosition.lerp(wanted, damp(r.follow, dt));
    _m2.lookAt(this.chasePosition, look, UP);
    const chaseQuat = new THREE.Quaternion().setFromRotationMatrix(_m2);

    // blend from the mount to the chase view, starting as the seat leaves
    const w = smoothstep(this.timeline.extraction + 0.15, this.timeline.extraction + 0.15 + r.transition, this.time);
    this.cameraPosition.lerpVectors(mountPos, this.chasePosition, w);
    this.cameraQuaternion.slerpQuaternions(mountQuat, chaseQuat, w);

    // shake from the charges and the rocket
    this.shake *= Math.exp(-5 * dt);
    if (this.shake > 0.002) {
      const s = this.shake * r.shake;
      this.cameraPosition.add(_v2.set(rand(-1, 1), rand(-1, 1), rand(-1, 1)).multiplyScalar(s));
      this.cameraQuaternion.multiply(_q2.setFromEuler(_euler.set(rand(-1, 1) * s * 0.2, rand(-1, 1) * s * 0.2, rand(-1, 1) * s * 0.3)));
    }
    if (this.camera && this.controlCamera && this.controlsCamera) {
      this.camera.position.copy(this.cameraPosition);
      this.camera.quaternion.copy(this.cameraQuaternion);
      this.camera.updateMatrixWorld();
    }
  }

  // ---------------------------------------------------------------------------------------------------
  // Effects
  // ---------------------------------------------------------------------------------------------------
  #explosion(at, size, inherit, fireball = false) {
    const v = new THREE.Vector3();
    this.glow.spawn(at, inherit, { life: fireball ? 0.35 : 0.14, size: 5 * size, grow: 3 * size, color: 0xfff8e0, colorEnd: 0xffa040, alpha: 1 });
    const sparks = Math.round(40 * size);
    for (let i = 0; i < sparks; i++) {
      v.set(rand(-1, 1), rand(-0.6, 1), rand(-1, 1)).normalize().multiplyScalar(rand(8, 30) * Math.sqrt(size)).add(inherit);
      this.glow.spawn(at, v, { life: rand(0.15, 0.45), size: rand(0.08, 0.2) * size, color: 0xfff2c0, colorEnd: 0xff5a10, drag: 2.5 });
    }
    for (let i = 0; i < 10 * size; i++) {
      v.set(rand(-1, 1), rand(-0.3, 1), rand(-1, 1)).multiplyScalar(4 * size).add(inherit);
      this.glow.spawn(at, v, { life: rand(0.15, 0.3) * (fireball ? 3 : 1), size: rand(0.8, 1.6) * size, grow: 2 * size, color: 0xffe0a0, colorEnd: 0xff3a00, drag: 4, rise: fireball ? 6 : 0 });
    }
    for (let i = 0; i < 14 * size; i++) {
      v.set(rand(-1, 1), rand(-0.2, 1), rand(-1, 1)).multiplyScalar(3 * size).addScaledVector(inherit, 0.5);
      this.smoke.spawn(at, v, { life: rand(1.5, 3.5) * (fireball ? 2 : 1), size: rand(0.6, 1.2) * size, grow: rand(2, 4) * size, color: 0x9a9890, colorEnd: fireball ? 0x2a2826 : 0x6f6d68, alpha: 0.55, drag: 1.2, rise: fireball ? 3 : 0.6 });
    }
    this.#flash(at, size * (fireball ? 2 : 1));
  }

  #rocketExhaust(run, thrustDir, dt) {
    const body = run.seatBody;
    run.emit = (run.emit ?? 0) + dt * 700;
    const nozzle = _v3.copy(body.position).addScaledVector(thrustDir, -0.55);
    const v = new THREE.Vector3();
    for (; run.emit >= 1; run.emit--) {
      v.copy(thrustDir).multiplyScalar(-rand(25, 45)).addScaledVector(body.velocity, 0.35).add(_v4.set(rand(-2, 2), rand(-2, 2), rand(-2, 2)));
      if (Math.random() < 0.55) this.glow.spawn(nozzle, v, { life: rand(0.06, 0.16), size: rand(0.25, 0.55), grow: 0.5, color: 0xfff6d0, colorEnd: 0xff6a10, drag: 3 });
      else this.smoke.spawn(nozzle, v.multiplyScalar(0.3), { life: rand(2, 4), size: rand(0.3, 0.6), grow: rand(1.5, 3), color: 0xd8d6d0, colorEnd: 0x8a8884, alpha: 0.5, drag: 2, rise: 0.4 });
    }
    this.#flash(nozzle, 0.8);
  }

  #dustBurst(at, size) {
    const v = new THREE.Vector3();
    for (let i = 0; i < 26 * size; i++) {
      v.set(rand(-1, 1), rand(0.2, 1), rand(-1, 1)).multiplyScalar(rand(2, 5));
      this.smoke.spawn(at, v, { life: rand(1, 2.5), size: rand(0.4, 0.9), grow: 1.5, color: 0x8a7458, colorEnd: 0x6a5a48, alpha: 0.6, drag: 2 });
    }
  }

  #flash(at, strength) {
    if (!this.light || strength < this.flash * 0.5) return;
    this.light.position.copy(at);
    this.flash = Math.max(this.flash, strength);
  }

  #updateEffects(dt) {
    // smoke rising from the wreck
    for (const source of this.smokeSources) {
      if (this.time > source.until) continue;
      source.acc += dt * source.rate * (1 - (this.time - this.crashTime) / (source.until - this.crashTime) * 0.7);
      for (; source.acc >= 1; source.acc--) {
        const p = _v1.copy(source.body.position).add(_v2.set(rand(-1.5, 1.5), rand(0, 1), rand(-1.5, 1.5)));
        this.smoke.spawn(p, _v2.set(rand(-0.5, 0.5), rand(2, 4), rand(-0.5, 0.5)), { life: rand(4, 7), size: rand(1, 2), grow: rand(5, 9), color: 0x3a3836, colorEnd: 0x6a6866, alpha: 0.5, drag: 0.8, rise: 2.5 });
        if (this.time - this.crashTime < 6 && Math.random() < 0.5) {
          this.glow.spawn(p, _v2.set(rand(-1, 1), rand(1, 3), rand(-1, 1)), { life: rand(0.3, 0.7), size: rand(0.6, 1.4), grow: 0.6, color: 0xffb040, colorEnd: 0xc02000, drag: 1, rise: 3 });
        }
      }
    }
    if (this.light) {
      this.flash *= Math.exp(-14 * dt);
      this.light.intensity = this.flash * this.flashIntensity;
    }
    // point sizes follow the view (pixels per metre at 1 m)
    if (this.camera?.isPerspectiveCamera) {
      const height = this.renderer ? this.renderer.getDrawingBufferSize(_v2d).y : (typeof window !== 'undefined' ? window.innerHeight * (window.devicePixelRatio || 1) : 800);
      const scale = height / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2));
      this.glow.material.uniforms.uScale.value = this.smoke.material.uniforms.uScale.value = scale;
    }
    this.glow.update(dt, (p, out) => this.windAt(p, out));
    this.smoke.update(dt, (p, out) => this.windAt(p, out));
  }

  /** Smoke brightness (e.g. lower at night) */
  set smokeBrightness(value) { this.smoke.material.uniforms.uBrightness.value = value; }

  /** Compile the parachute and particle shaders now, so the first ejection doesn't stutter. */
  precompile(renderer = this.renderer, camera = this.camera) {
    if (!renderer || !camera) return;
    const shown = this.chutes.map((c) => c.group.visible);
    this.chutes.forEach((c) => { c.group.visible = true; c.group.position.copy(camera.position).add(_v1.set(0, -2, -10).applyQuaternion(camera.quaternion)); });
    renderer.compile(this.scene, camera);
    this.chutes.forEach((c, i) => { c.group.visible = shown[i]; });
  }

  #yawOf(q) {
    const f = _v4.set(0, 0, -1).applyQuaternion(q);
    return Math.atan2(-f.x, -f.z);
  }

  dispose() {
    this.reset();
    if (this._down) { window.removeEventListener('keydown', this._down); window.removeEventListener('keyup', this._up); }
    this.glow.dispose();
    this.smoke.dispose();
    this.chutes.forEach((c) => { c.group.removeFromParent(); c.dispose?.(); });
    this.light?.removeFromParent();
  }
}

const _zero = new THREE.Vector3();
const _v2d = new THREE.Vector2();
const rand = (a, b) => a + Math.random() * (b - a);
