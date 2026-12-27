import * as THREE from 'three';
import type { AnimationInfo } from '../types/mirror.js';

export type AnimationTrackState = 'running' | 'paused' | 'stopped';

export interface ActiveAnimationTrack {
  visualId: string;
  config: AnimationInfo;
  state: AnimationTrackState;
  startTimeSec: number;
  lastT: number;
  pausedT: number | null;
  accelerate: boolean;
}

const ANIM_ALIASES: Record<string, string> = {
  rotating: 'rotate',
  spinning: 'spin',
  orbiting: 'orbit',
  bouncing: 'bounce',
  pulsing: 'pulse',
  oscillating: 'oscillate',
  hovering: 'hover',
  falling: 'fall',
  swinging: 'swing',
  shaking: 'shake',
  flipping: 'flip',
  scaling: 'scale',
  moving: 'move',
  glowing: 'glow',
  illuminate: 'glow',
  illuminating: 'glow',
  light_up: 'glow',
  shine: 'glow',
  shining: 'glow',
  brighten: 'glow',
  brightening: 'glow',
  floating: 'float',
  levitate: 'float',
  levitating: 'float',
  jumping: 'jump',
  hop: 'jump',
  hopping: 'jump',
  leap: 'jump',
  leaping: 'jump',
  wobbling: 'wobble',
  jiggle: 'wobble',
  jiggling: 'wobble',
  tilt: 'wobble',
  tilting: 'wobble',
  rock: 'wobble',
  rocking: 'wobble',
  breathing: 'breathe',
  sigh: 'breathe',
  sighing: 'breathe',
  playing: 'play',
  wag: 'play',
  wagging: 'play',
  frisk: 'play',
  frisking: 'play',
  dance: 'play',
  dancing: 'play',
  perform: 'play',
  performing: 'play',
  operating: 'operate',
  turn_on: 'turn_on',
  power_on: 'turn_on',
  turn_off: 'stop',
  power_off: 'stop',
  stopped: 'stop',
  paused: 'pause',
  resumed: 'resume',
};

type ChildAnimRole = 'tail' | 'head' | 'ear' | 'rotor' | 'flame';

interface ChildPoseEntry {
  obj: THREE.Object3D;
  role: ChildAnimRole;
  pos: THREE.Vector3;
  rot: THREE.Euler;
  quat: THREE.Quaternion;
  scale: THREE.Vector3;
}

interface EmissiveBaseline {
  emissiveHex: number;
  emissiveIntensity: number;
}

interface MaterialBaseSnapshotLike {
  emissiveHex?: number | null;
  emissiveIntensity?: number;
}

function classifyChildAnimRole(child: THREE.Object3D): ChildAnimRole | null {
  const rawRole = child.userData?.animRole;
  if (
    rawRole === 'tail' ||
    rawRole === 'head' ||
    rawRole === 'ear' ||
    rawRole === 'rotor' ||
    rawRole === 'flame'
  ) {
    return rawRole;
  }
  const name = (child.name || '').toLowerCase();
  if (!name) return null;
  if (/(?:^|_)rotor(?:_|\d|$)/.test(name) || name === 'rotor_pivot' || name === 'fan_blades_p0') {
    return 'rotor';
  }
  if (/(?:^|_)flame(?:_|\d|$)/.test(name) || name === 'candle_flame') {
    return 'flame';
  }
  if (/(?:^|_)tail(?:_|\d|$)/.test(name) || name === 'cat_tail_p0' || name === 'dog_tail_p0') {
    return 'tail';
  }
  if (/(?:^|_)head(?:_|\d|$)/.test(name) || name === 'cat_head_p0' || name === 'dog_head_p0') {
    return 'head';
  }
  if (/(?:^|_)ear(?:_[lr]|_|\d|$)/.test(name) || name === 'ear_l_p0' || name === 'ear_r_p0') {
    return 'ear';
  }
  return null;
}

export function normalizeAnimType(raw?: string | null): string {
  if (!raw) return 'none';
  const lower = raw.trim().toLowerCase();
  return ANIM_ALIASES[lower] ?? lower;
}

export class AnimationEngine {
  private tracks = new Map<string, ActiveAnimationTrack>();
  private basePoses = new Map<
    string,
    { pos: THREE.Vector3; rot: THREE.Euler; scale: THREE.Vector3 }
  >();
  private childBasePoses = new Map<string, ChildPoseEntry[]>();
  private materialEmissiveBaselines = new WeakMap<THREE.Material, EmissiveBaseline>();
  private glowActiveVisuals = new Set<string>();

  registerBasePose(visualId: string, obj: THREE.Object3D): void {
    this.basePoses.set(visualId, {
      pos: obj.position.clone(),
      rot: obj.rotation.clone(),
      scale: obj.scale.clone(),
    });
    const children: ChildPoseEntry[] = [];
    obj.traverse((child) => {
      if (child === obj) return;
      const role = classifyChildAnimRole(child);
      if (role) {
        children.push({
          obj: child,
          role,
          pos: child.position.clone(),
          rot: child.rotation.clone(),
          quat: child.quaternion.clone(),
          scale: child.scale.clone(),
        });
      }
    });
    this.childBasePoses.set(visualId, children);
  }

  rebase(visualId: string, obj: THREE.Object3D): void {
    this.registerBasePose(visualId, obj);
  }

  updateBaseSpatial(visualId: string, pos: THREE.Vector3, scale: THREE.Vector3): void {
    const existing = this.basePoses.get(visualId);
    if (existing) {
      existing.pos.copy(pos);
      existing.scale.copy(scale);
    }
  }

  unregister(visualId: string): void {
    this.tracks.delete(visualId);
    this.basePoses.delete(visualId);
    this.childBasePoses.delete(visualId);
    this.glowActiveVisuals.delete(visualId);
  }

  clear(): void {
    this.tracks.clear();
    this.basePoses.clear();
    this.childBasePoses.clear();
    this.glowActiveVisuals.clear();
  }

  getTrack(visualId: string): ActiveAnimationTrack | null {
    return this.tracks.get(visualId) ?? null;
  }

  start(
    visualId: string,
    info: AnimationInfo,
    options: { accelerate?: boolean; nowSec?: number } = {}
  ): void {
    const nowSec = options.nowSec ?? performance.now() / 1000;
    const type = normalizeAnimType(info.type ?? info.state);

    if (type === 'pause') {
      this.pause(visualId);
      return;
    }
    if (type === 'resume') {
      this.resume(visualId, nowSec);
      return;
    }
    if (type === 'stop' || type === 'none') {
      this.stop(visualId);
      return;
    }

    const prev = this.tracks.get(visualId);
    const speed = Math.max(0.25, Math.min(4.0, info.speed || 1.0));
    this.tracks.set(visualId, {
      visualId,
      config: { ...info, type, speed },
      state: 'running',
      startTimeSec: prev && prev.config.type === type ? prev.startTimeSec : nowSec,
      lastT: prev?.lastT ?? 0,
      pausedT: null,
      accelerate: Boolean(options.accelerate),
    });
  }

  pause(visualId: string): void {
    const track = this.tracks.get(visualId);
    if (!track) return;
    track.state = 'paused';
    track.pausedT = track.lastT;
  }

  resume(visualId: string, nowSec = performance.now() / 1000): void {
    const track = this.tracks.get(visualId);
    if (!track) return;
    if (track.state === 'paused' && track.pausedT !== null) {
      track.startTimeSec = nowSec - track.pausedT;
    }
    track.state = 'running';
    track.pausedT = null;
  }

  stop(visualId: string, obj?: THREE.Object3D | null): void {
    const existing = this.tracks.get(visualId);
    if (existing) {
      existing.state = 'stopped';
      existing.config = { ...existing.config, type: 'stop', state: 'stopped' };
    } else {
      this.tracks.set(visualId, {
        visualId,
        config: {
          type: 'stop',
          state: 'stopped',
          speed: 1.0,
          direction: 1.0,
          intensity: 1.0,
          transition_seconds: 0.25,
          axis: 'y',
          distance: 0.5,
          loop: false,
          target_node: null,
          pivot_node: null,
        },
        state: 'stopped',
        startTimeSec: 0,
        lastT: 0,
        pausedT: 0,
        accelerate: false,
      });
    }
    if (obj) {
      this.restoreBasePose(visualId, obj);
      this.restoreBaseEmissives(visualId, obj);
      this.setFlameVisibility(visualId, obj, false);
    }
  }

  private setFlameVisibility(visualId: string, obj: THREE.Object3D, visible: boolean): void {
    const children = this.childBasePoses.get(visualId);
    if (children) {
      for (const c of children) {
        if (c.role === 'flame') {
          c.obj.visible = visible;
        }
      }
      return;
    }
    obj.traverse((node) => {
      if (classifyChildAnimRole(node) === 'flame') {
        node.visible = visible;
      }
    });
  }

  restoreBasePose(visualId: string, obj: THREE.Object3D): void {
    const base = this.basePoses.get(visualId);
    if (base) {
      obj.position.copy(base.pos);
      obj.rotation.copy(base.rot);
      obj.scale.copy(base.scale);
    }
    const children = this.childBasePoses.get(visualId);
    if (children) {
      for (const c of children) {
        c.obj.position.copy(c.pos);
        if (c.quat.x === 0 && c.quat.y === 0 && c.quat.z === 0 && c.quat.w === 1) {
          c.obj.rotation.set(0, 0, 0, c.rot.order);
        } else {
          c.obj.quaternion.copy(c.quat);
        }
        c.obj.scale.copy(c.scale);
      }
    }
    if (this.glowActiveVisuals.has(visualId)) {
      this.restoreBaseEmissives(visualId, obj);
    }
  }

  private getBaselineForMaterial(
    mesh: THREE.Mesh,
    mat: THREE.Material,
    idx: number
  ): EmissiveBaseline | null {
    const std = mat as THREE.MeshStandardMaterial;
    if (!std.emissive || typeof std.emissiveIntensity !== 'number') {
      return null;
    }
    const snaps = mesh.userData?.baseMaterialSnapshots as MaterialBaseSnapshotLike[] | undefined;
    const snap = Array.isArray(snaps) ? snaps[idx] : undefined;
    if (snap && snap.emissiveHex !== undefined) {
      return {
        emissiveHex: snap.emissiveHex ?? 0x000000,
        emissiveIntensity: typeof snap.emissiveIntensity === 'number' ? snap.emissiveIntensity : 0,
      };
    }
    let baseline = this.materialEmissiveBaselines.get(mat);
    if (!baseline) {
      baseline = {
        emissiveHex: std.emissive.getHex(),
        emissiveIntensity: std.emissiveIntensity,
      };
      this.materialEmissiveBaselines.set(mat, baseline);
    }
    return baseline;
  }

  private restoreBaseEmissives(visualId: string, obj: THREE.Object3D): void {
    obj.traverse((node) => {
      const mesh = node as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      mats.forEach((mat, idx) => {
        const std = mat as THREE.MeshStandardMaterial;
        if (!std.emissive || typeof std.emissiveIntensity !== 'number') return;
        const snaps = mesh.userData?.baseMaterialSnapshots as MaterialBaseSnapshotLike[] | undefined;
        const snap = Array.isArray(snaps) ? snaps[idx] : undefined;
        if (snap && snap.emissiveHex !== undefined) {
          std.emissive.setHex(snap.emissiveHex ?? 0x000000);
          std.emissiveIntensity = typeof snap.emissiveIntensity === 'number' ? snap.emissiveIntensity : 0;
          return;
        }
        const baseline = this.materialEmissiveBaselines.get(mat);
        if (baseline) {
          std.emissive.setHex(baseline.emissiveHex);
          std.emissiveIntensity = baseline.emissiveIntensity;
        }
      });
    });
    this.glowActiveVisuals.delete(visualId);
  }

  private applyIndicatorGlow(
    visualId: string,
    obj: THREE.Object3D,
    effT: number,
    spd: number,
    inten: number
  ): void {
    let foundIndicator = false;
    const pulse = 0.85 + 0.15 * Math.sin(effT * spd * 3.0);
    const clampedInten = Math.min(2.0, inten);

    obj.traverse((node) => {
      const mesh = node as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      if (mesh.userData?.glowRole !== 'indicator') return;
      foundIndicator = true;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      mats.forEach((mat, idx) => {
        const baseline = this.getBaselineForMaterial(mesh, mat, idx);
        if (!baseline) return;
        const std = mat as THREE.MeshStandardMaterial;
        std.emissive.setHex(0x22c55e);
        std.emissiveIntensity = 1.4 * pulse * clampedInten;
      });
    });

    if (foundIndicator) {
      this.glowActiveVisuals.add(visualId);
    }
  }

  private applyGlow(visualId: string, obj: THREE.Object3D, effT: number, spd: number, inten: number): void {
    let hasGlowRoles = false;
    obj.traverse((node) => {
      const mesh = node as THREE.Mesh;
      if (!mesh.isMesh) return;
      const role = mesh.userData?.glowRole;
      if (role === 'filament' || role === 'glass' || role === 'indicator') {
        hasGlowRoles = true;
      }
    });

    const ramp = 0.65 + 0.35 * Math.min(1, effT / 0.35);
    const shimmer = 0.88 + 0.12 * Math.sin(effT * spd * 3.2);
    const clampedInten = Math.min(2.0, inten);

    obj.traverse((node) => {
      const mesh = node as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const role = mesh.userData?.glowRole as string | undefined;
      if (hasGlowRoles && role !== 'filament' && role !== 'glass' && role !== 'indicator') {
        return;
      }
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      mats.forEach((mat, idx) => {
        const baseline = this.getBaselineForMaterial(mesh, mat, idx);
        if (!baseline) return;
        const std = mat as THREE.MeshStandardMaterial;
        if (role === 'filament') {
          std.emissive.setHex(0xffb703);
          std.emissiveIntensity = (2.4 + 0.4 * shimmer) * ramp * clampedInten;
        } else if (role === 'glass') {
          std.emissive.setHex(0xffd166);
          std.emissiveIntensity = (0.52 + 0.14 * shimmer) * ramp * clampedInten;
        } else if (role === 'indicator') {
          std.emissive.setHex(0x22c55e);
          std.emissiveIntensity = 1.4 * ramp * clampedInten;
        } else {
          std.emissive.setHex(0xfbbf24);
          std.emissiveIntensity = baseline.emissiveIntensity + (0.65 + 0.18 * shimmer) * ramp * clampedInten;
        }
      });
    });
    this.glowActiveVisuals.add(visualId);
  }

  apply(visualId: string, obj: THREE.Object3D, nowSec = performance.now() / 1000): number {
    this.restoreBasePose(visualId, obj);

    const track = this.tracks.get(visualId);
    if (!track) {
      // Gentle default turntable showcase
      const t = nowSec * 0.55;
      obj.rotation.y += t;
      return nowSec;
    }

    if (track.state === 'stopped' || track.config.type === 'stop' || track.config.type === 'none') {
      this.setFlameVisibility(visualId, obj, false);
      return track.pausedT ?? 0;
    }

    let effT: number;
    if (track.state === 'paused') {
      if (track.pausedT === null) {
        track.pausedT = track.lastT;
      }
      effT = track.pausedT;
    } else {
      effT = Math.max(0, nowSec - track.startTimeSec);
      track.lastT = effT;
    }

    const cfg = track.config;
    const spd = Math.max(0.25, Math.min(4.0, cfg.speed || 1.0));
    const sgn = cfg.direction < 0 ? -1 : 1;
    const inten = Math.max(0.1, cfg.intensity || 1.0);
    const axis = (cfg.axis || 'y').toLowerCase();
    const atype = normalizeAnimType(cfg.type);

    switch (atype) {
      case 'rotate': {
        const angle = sgn * spd * 1.6 * effT;
        if (axis === 'x') obj.rotation.x += angle;
        else if (axis === 'z') obj.rotation.z += angle;
        else obj.rotation.y += angle;
        break;
      }
      case 'spin': {
        if (track.accelerate) {
          const rampS = 5.5;
          const w0 = 1.4;
          const wMax = 18.0;
          let spinPhase: number;
          if (effT <= rampS) {
            const u = effT / rampS;
            spinPhase = (w0 * effT + (wMax - w0) * rampS * (u ** 3 - 0.5 * u ** 4)) * spd * sgn;
          } else {
            const thetaRamp = w0 * rampS + (wMax - w0) * rampS * 0.5;
            spinPhase = (thetaRamp + wMax * (effT - rampS)) * spd * sgn;
          }
          obj.rotation.y += spinPhase;
          obj.rotation.x += 0.3 * Math.sin(effT * 1.4);
        } else {
          obj.rotation.y += sgn * spd * 3.1 * effT;
        }
        break;
      }
      case 'orbit': {
        const ang = sgn * spd * 1.8 * effT;
        const rad = Math.max(0.25, cfg.distance || 0.45) * inten;
        obj.position.x += rad * (Math.cos(ang) - 1);
        obj.position.z += rad * Math.sin(ang);
        obj.rotation.y += ang;
        break;
      }
      case 'bounce': {
        const dy = Math.abs(Math.sin(effT * spd * 2.5)) * 0.35 * inten;
        obj.position.y += dy;
        break;
      }
      case 'hover':
      case 'oscillate': {
        obj.position.y += Math.sin(effT * spd * 2.4) * 0.22 * inten;
        obj.rotation.z += 0.08 * inten * Math.sin(effT * spd * 1.7);
        break;
      }
      case 'float': {
        const clampedInten = Math.min(1.5, inten);
        obj.position.y += (0.045 + 0.045 * Math.sin(effT * spd * 1.8)) * clampedInten;
        obj.rotation.z += 0.035 * clampedInten * Math.sin(effT * spd * 1.2);
        obj.rotation.x += 0.02 * clampedInten * Math.cos(effT * spd * 0.9);
        break;
      }
      case 'jump': {
        const clampedInten = Math.min(1.6, inten);
        const hop = Math.abs(Math.sin(effT * spd * 3.2));
        obj.position.y += hop * 0.18 * clampedInten;
        const stretch = 1 + 0.07 * (hop - 0.3) * clampedInten;
        const xzScale = 1 / Math.sqrt(Math.max(0.75, stretch));
        obj.scale.x *= xzScale;
        obj.scale.y *= Math.max(0.75, stretch);
        obj.scale.z *= xzScale;
        break;
      }
      case 'wobble': {
        const clampedInten = Math.min(1.6, inten);
        obj.rotation.z += sgn * 0.22 * clampedInten * Math.sin(effT * spd * 4.5);
        obj.rotation.x += 0.14 * clampedInten * Math.cos(effT * spd * 3.6);
        break;
      }
      case 'breathe': {
        const clampedInten = Math.min(1.8, inten);
        const factor = 1.0 + 0.055 * (0.5 - 0.5 * Math.cos(effT * spd * 1.6)) * clampedInten;
        obj.scale.multiplyScalar(factor);
        break;
      }
      case 'glow': {
        this.setFlameVisibility(visualId, obj, true);
        this.applyGlow(visualId, obj, effT, spd, inten);
        const children = this.childBasePoses.get(visualId);
        if (children) {
          for (const c of children) {
            if (c.role === 'flame') {
              c.obj.visible = true;
              c.obj.rotation.z =
                c.rot.z + 0.09 * Math.sin(effT * spd * 9.5) * Math.cos(effT * spd * 4.3);
              const flick = 1 + 0.08 * Math.sin(effT * spd * 11.0);
              const xzScale = 1 / Math.sqrt(Math.max(0.8, flick));
              c.obj.scale.set(c.scale.x * xzScale, c.scale.y * flick, c.scale.z * xzScale);
            }
          }
        }
        break;
      }
      case 'operate': {
        const children = this.childBasePoses.get(visualId) ?? [];
        let hasRotor = false;
        for (const c of children) {
          if (c.role === 'rotor') {
            hasRotor = true;
            const spinAxis = String(c.obj.userData?.spinAxis || 'z').toLowerCase();
            const delta = sgn * spd * 5.2 * effT;
            if (spinAxis === 'x') c.obj.rotateX(delta);
            else if (spinAxis === 'y') c.obj.rotateY(delta);
            else c.obj.rotateZ(delta);
          }
        }
        this.applyIndicatorGlow(visualId, obj, effT, spd, inten);
        if (!hasRotor) {
          obj.rotation.y += sgn * spd * 1.6 * effT;
        }
        break;
      }
      case 'play': {
        const clampedInten = Math.min(1.5, inten);
        obj.position.y += Math.abs(Math.sin(effT * spd * 3.4)) * 0.09 * clampedInten;
        obj.rotation.y += sgn * 0.14 * clampedInten * Math.sin(effT * spd * 2.2);
        obj.rotation.z += 0.08 * clampedInten * Math.sin(effT * spd * 3.4);
        const children = this.childBasePoses.get(visualId);
        if (children) {
          for (const c of children) {
            if (c.role === 'tail') {
              c.obj.rotation.y = c.rot.y + 0.45 * clampedInten * Math.sin(effT * spd * 7.5);
              c.obj.rotation.z = c.rot.z + 0.18 * clampedInten * Math.cos(effT * spd * 7.5);
            } else if (c.role === 'head') {
              c.obj.rotation.z = c.rot.z + 0.14 * clampedInten * Math.sin(effT * spd * 2.6);
              c.obj.rotation.y = c.rot.y + 0.12 * clampedInten * Math.sin(effT * spd * 1.8);
            } else if (c.role === 'ear') {
              c.obj.rotation.x = c.rot.x + 0.12 * clampedInten * Math.sin(effT * spd * 5.2);
            }
          }
        }
        break;
      }
      case 'fall': {
        const span = 1.1 * inten;
        const travel = (effT * spd * 0.85) % span;
        obj.position.y -= travel - span * 0.4;
        break;
      }
      case 'pulse':
      case 'scale': {
        const factor = Math.max(0.35, 1.0 + 0.24 * inten * Math.sin(effT * spd * 2.5));
        obj.scale.multiplyScalar(factor);
        break;
      }
      case 'swing': {
        obj.rotation.z += sgn * 0.48 * inten * Math.sin(effT * spd * 2.4);
        break;
      }
      case 'shake': {
        obj.position.x += 0.1 * inten * Math.sin(effT * spd * 11.3);
        obj.position.y += 0.05 * inten * Math.sin(effT * spd * 14.7);
        break;
      }
      case 'flip': {
        obj.rotation.x += sgn * spd * 2.4 * effT;
        break;
      }
      case 'move': {
        const dist = Math.max(0.2, cfg.distance || 0.4) * inten;
        obj.position.x += sgn * dist * Math.sin(effT * spd * 2.2);
        break;
      }
      default: {
        obj.rotation.y += effT * 0.55;
        break;
      }
    }

    return effT;
  }
}
