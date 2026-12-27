import { after, before, describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

import type { AssetManifest, CatalogModelEntry } from '../../src/types/mirror.js';
import { MagicMirrorPipeline } from '../../src/fusion/multimodalEngine.js';
import { AnimationEngine, normalizeAnimType } from '../../src/scene3d/animationEngine.js';
import {
  MirrorScene3D,
  articulateLoadedModel,
  disposeObject3D,
} from '../../src/scene3d/mirrorScene3d.js';
import { buildProceduralModel, isProceduralConcept } from '../../src/scene3d/proceduralModels.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function loadManifestCatalog(): CatalogModelEntry[] {
  const candidates = [
    path.resolve(__dirname, '../../../assets/manifest.json'),
    path.resolve(__dirname, '../../public/assets/manifest.json'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      const raw = fs.readFileSync(candidate, 'utf-8');
      const parsed = JSON.parse(raw) as AssetManifest;
      return parsed.models;
    }
  }
  throw new Error(`Could not locate manifest.json in: ${candidates.join(', ')}`);
}

class MockClassList {
  private set = new Set<string>();
  constructor(initial = '') {
    for (const t of initial.split(/\s+/).filter(Boolean)) this.set.add(t);
  }
  add(...tokens: string[]): void {
    for (const t of tokens) if (t) this.set.add(t);
  }
  remove(...tokens: string[]): void {
    for (const t of tokens) this.set.delete(t);
  }
  contains(token: string): boolean {
    return this.set.has(token);
  }
  toggle(token: string, force?: boolean): boolean {
    if (force === true) {
      this.set.add(token);
      return true;
    }
    if (force === false) {
      this.set.delete(token);
      return false;
    }
    if (this.set.has(token)) {
      this.set.delete(token);
      return false;
    }
    this.set.add(token);
    return true;
  }
  toString(): string {
    return Array.from(this.set).join(' ');
  }
}

interface Recorded2DOps {
  calls: string[];
  fillStyles: string[];
  strokeStyles: string[];
}

function createMock2DContext(): { ctx: CanvasRenderingContext2D; ops: Recorded2DOps } {
  const ops: Recorded2DOps = { calls: [], fillStyles: [], strokeStyles: [] };
  let _fillStyle = '#000000';
  let _strokeStyle = '#000000';
  const rec = (name: string) => () => {
    ops.calls.push(name);
  };
  const ctx = {
    save: rec('save'),
    restore: rec('restore'),
    clearRect: rec('clearRect'),
    setTransform: rec('setTransform'),
    translate: rec('translate'),
    rotate: rec('rotate'),
    scale: rec('scale'),
    beginPath: rec('beginPath'),
    closePath: rec('closePath'),
    moveTo: rec('moveTo'),
    lineTo: rec('lineTo'),
    arc: rec('arc'),
    ellipse: rec('ellipse'),
    quadraticCurveTo: rec('quadraticCurveTo'),
    bezierCurveTo: rec('bezierCurveTo'),
    rect: rec('rect'),
    roundRect: rec('roundRect'),
    fill: () => {
      ops.calls.push('fill');
      ops.fillStyles.push(_fillStyle);
    },
    stroke: () => {
      ops.calls.push('stroke');
      ops.strokeStyles.push(_strokeStyle);
    },
    fillRect: () => {
      ops.calls.push('fillRect');
      ops.fillStyles.push(_fillStyle);
    },
    strokeRect: () => {
      ops.calls.push('strokeRect');
      ops.strokeStyles.push(_strokeStyle);
    },
    fillText: rec('fillText'),
    strokeText: rec('strokeText'),
    drawImage: rec('drawImage'),
    setLineDash: rec('setLineDash'),
    measureText: (t: string) => ({ width: t.length * 8 }),
    createRadialGradient: () => ({ addColorStop: () => {} }),
    createLinearGradient: () => ({ addColorStop: () => {} }),
    get fillStyle() {
      return _fillStyle;
    },
    set fillStyle(v: string) {
      _fillStyle = String(v);
    },
    get strokeStyle() {
      return _strokeStyle;
    },
    set strokeStyle(v: string) {
      _strokeStyle = String(v);
    },
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    globalAlpha: 1,
    shadowBlur: 0,
    shadowColor: 'transparent',
    font: '',
  } as unknown as CanvasRenderingContext2D;
  return { ctx, ops };
}

class MockElement {
  tagName: string;
  children: MockElement[] = [];
  parentNode: MockElement | null = null;
  attributes = new Map<string, string>();
  style: Record<string, string> = {};
  classList = new MockClassList();
  width = 640;
  height = 400;
  textContent = '';
  mock2d: { ctx: CanvasRenderingContext2D; ops: Recorded2DOps } | null = null;

  constructor(tagName: string, enable2d = false) {
    this.tagName = tagName.toUpperCase();
    if (enable2d && this.tagName === 'CANVAS') {
      this.mock2d = createMock2DContext();
    }
  }

  get className(): string {
    return this.classList.toString();
  }
  set className(val: string) {
    this.classList = new MockClassList(val);
  }
  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
    if (name === 'class') this.classList = new MockClassList(value);
  }
  getAttribute(name: string): string | null {
    if (name === 'class') return this.className;
    return this.attributes.get(name) ?? null;
  }
  appendChild<T extends MockElement>(child: T): T {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  addEventListener(): void {}
  removeEventListener(): void {}
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 640, height: 400 };
  }
  getContext(type: string) {
    if (type === '2d' && this.mock2d) return this.mock2d.ctx;
    return null;
  }
}

function assertAllFiniteTransforms(root: THREE.Object3D, label: string): void {
  root.traverse((obj) => {
    for (const v of [
      obj.position.x,
      obj.position.y,
      obj.position.z,
      obj.rotation.x,
      obj.rotation.y,
      obj.rotation.z,
      obj.scale.x,
      obj.scale.y,
      obj.scale.z,
    ]) {
      assert.ok(Number.isFinite(v), `Expected finite transform on ${label} (${obj.name}), got ${v}`);
    }
  });
}

describe('R1-R3 Models, Color Updates, Power State, Size & Extended Animations', () => {
  const prevDocument = globalThis.document;
  const prevWindow = (globalThis as Record<string, unknown>).window;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;

  let catalog: CatalogModelEntry[] = [];
  let enableCanvas2d = false;

  before(() => {
    catalog = loadManifestCatalog();
    (globalThis as Record<string, unknown>).document = {
      createElement: (tag: string) => new MockElement(tag, enableCanvas2d),
    };
    (globalThis as Record<string, unknown>).window = { devicePixelRatio: 1 };
    (globalThis as Record<string, unknown>).requestAnimationFrame = () => 1;
    (globalThis as Record<string, unknown>).cancelAnimationFrame = () => {};
  });

  after(() => {
    (globalThis as Record<string, unknown>).document = prevDocument;
    (globalThis as Record<string, unknown>).window = prevWindow;
    (globalThis as Record<string, unknown>).requestAnimationFrame = prevRaf;
    (globalThis as Record<string, unknown>).cancelAnimationFrame = prevCancelRaf;
  });

  describe('R2: Apple creation, color phrases, subpart tint protection & 2D fallback', () => {
    it('updates existing apple visual across all color phrasings without creating bogus "apple color" entity', () => {
      const phrases = [
        'change apple color to green',
        "change the apple's color to green",
        'change the color of apple to green',
        'change its color to green',
      ];

      for (const phrase of phrases) {
        const pipeline = new MagicMirrorPipeline(catalog);
        const createStep = pipeline.processText('create a red apple');
        assert.equal(createStep.plan.action, 'CREATE');
        assert.equal(createStep.plan.concept, 'apple');
        assert.ok(createStep.plan.semantic_state?.properties.includes('color:red'));
        const appleId = createStep.plan.visual_id;
        assert.ok(appleId);

        const colorStep = pipeline.processText(phrase);
        assert.equal(colorStep.plan.action, 'UPDATE', `Expected UPDATE for "${phrase}"`);
        assert.equal(colorStep.plan.visual_id, appleId);
        assert.equal(colorStep.plan.concept, 'apple');
        assert.ok(colorStep.plan.semantic_state?.properties.includes('color:green'));
        assert.equal(pipeline.fusionEngine.getActiveVisual()?.concept, 'apple');
        assert.equal(pipeline.fusionEngine.getActiveVisual()?.color, 'green');
      }
    });

    it('builds procedural apple and tints apple body green while stem/leaf keep natural colors', () => {
      assert.equal(isProceduralConcept('apple'), true);
      const proc = buildProceduralModel('apple');
      assert.ok(proc.group.children.length >= 2);

      const container = new MockElement('div') as unknown as HTMLElement;
      const scene3d = new MirrorScene3D(container, {
        catalog,
        loadGltfFn: async () => new THREE.Group(),
      });

      const meshes: THREE.Mesh[] = [];
      proc.group.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
      });
      assert.ok(meshes.length >= 3, 'Expected apple body, stem, and leaf meshes');

      const protectedMeshes = meshes.filter((m) => Boolean(m.userData?.skipColorTint));
      const tintableMeshes = meshes.filter((m) => !m.userData?.skipColorTint);
      assert.ok(protectedMeshes.length >= 2, 'Expected stem/leaf marked skipColorTint=true');
      assert.ok(tintableMeshes.length >= 1, 'Expected tintable apple body mesh');

      const origProtectedColors = protectedMeshes.map((m) =>
        (m.material as THREE.MeshStandardMaterial).color.getHex()
      );

      scene3d.applyColorTint(proc.group, 'green');

      protectedMeshes.forEach((m, idx) => {
        assert.equal(
          (m.material as THREE.MeshStandardMaterial).color.getHex(),
          origProtectedColors[idx],
          'Expected stem/leaf color to remain unchanged when tinting apple'
        );
      });

      const bodyColor = (tintableMeshes[0].material as THREE.MeshStandardMaterial).color;
      assert.ok(bodyColor.g > bodyColor.r && bodyColor.g > bodyColor.b, 'Expected green apple body');

      disposeObject3D(proc.group, true);
      scene3d.destroy();
    });
  });

  describe('R3: Power State (Turn On / Turn Off), Short Aliases & Articulated Models', () => {
    it('routes named, bare, short-alias, and idle turn on / turn off commands in MagicMirrorPipeline', () => {
      const cases: Array<[string, string]> = [
        ['electric bulb', 'turn off the bulb'],
        ['electric motor', 'turn off the motor'],
        ['desk lamp', 'turn off the lamp'],
        ['wind turbine', 'turn off the windmill'],
        ['fan', 'turn off the ceiling fan'],
        ['candle', 'turn off the candle'],
        ['cat', 'turn off the cat'],
      ];

      for (const [concept, shortOff] of cases) {
        const pipeline = new MagicMirrorPipeline(catalog);
        const created = pipeline.processText(`show me a ${concept}`);
        assert.equal(created.plan.action, 'CREATE');
        const vid = created.plan.visual_id!;

        const onStep = pipeline.processText('turn on');
        assert.equal(onStep.plan.action, 'ANIMATE');
        assert.equal(onStep.plan.visual_id, vid);
        assert.ok(onStep.plan.animation);
        assert.notEqual(normalizeAnimType(onStep.plan.animation.type), 'stop');

        const offStep = pipeline.processText(shortOff);
        assert.equal(offStep.plan.action, 'ANIMATE', `Expected ANIMATE(stop) for "${shortOff}"`);
        assert.equal(offStep.plan.visual_id, vid);
        assert.equal(normalizeAnimType(offStep.plan.animation?.type ?? offStep.plan.animation?.state), 'stop');
      }

      // Idle turn off must return NONE without spawning a visual
      for (const idlePhrase of ['turn off', 'turn off the bulb', 'switch off the motor', 'shut off the lamp']) {
        const idlePipeline = new MagicMirrorPipeline(catalog);
        const step = idlePipeline.processText(idlePhrase);
        assert.equal(step.plan.action, 'NONE', `Expected NONE when idle for "${idlePhrase}"`);
        assert.equal(idlePipeline.fusionEngine.getActiveVisual(), null);
      }

      // One-shot "turn on the electric bulb" when idle -> CREATE with active glow/turn_on animation
      const oneShotPipeline = new MagicMirrorPipeline(catalog);
      const oneShot = oneShotPipeline.processText('turn on the electric bulb');
      assert.equal(oneShot.plan.action, 'CREATE');
      assert.ok(oneShot.plan.animation, 'Expected CREATE plan to include animation on one-shot turn on');
      assert.notEqual(normalizeAnimType(oneShot.plan.animation.type), 'stop');
    });

    it('AnimationEngine.stop() halts default turntable spin even when no prior track existed', () => {
      const anim = new AnimationEngine();
      const obj = new THREE.Group();
      anim.registerBasePose('vis-idle-stop', obj);

      // Immediately stop before starting any track (simulates "turn off" right after CREATE)
      anim.stop('vis-idle-stop', obj);

      anim.apply('vis-idle-stop', obj, 1.0);
      const rotAfterFrame1 = obj.rotation.y;
      anim.apply('vis-idle-stop', obj, 3.5);
      const rotAfterFrame2 = obj.rotation.y;

      assert.equal(rotAfterFrame1, 0, 'Expected zero turntable rotation after stop()');
      assert.equal(rotAfterFrame2, 0, 'Expected rotation to stay frozen across frames after stop()');
    });

    it('articulates rotor subparts for motor, wind turbine & fan under operate while keeping housing stationary', () => {
      for (const concept of ['electric motor', 'wind turbine', 'fan']) {
        assert.equal(isProceduralConcept(concept), true, `Expected ${concept} to have procedural builder`);
        const { group } = buildProceduralModel(concept);

        const rotors: THREE.Object3D[] = [];
        group.traverse((child) => {
          if (child.userData?.animRole === 'rotor' || /rotor|blade/i.test(child.name)) {
            rotors.push(child);
          }
        });
        assert.ok(rotors.length >= 1, `Expected rotor subpart on ${concept}`);

        const anim = new AnimationEngine();
        anim.registerBasePose('vis-rot', group);
        anim.start(
          'vis-rot',
          {
            type: 'operate',
            speed: 1,
            direction: 1,
            intensity: 1,
            transition_seconds: 0,
            axis: 'z',
            distance: 0,
            loop: true,
          },
          { nowSec: 0 }
        );

        anim.apply('vis-rot', group, 0.5);
        const rotA = rotors.map((r) => [r.rotation.x, r.rotation.y, r.rotation.z]);
        const rootRotA = [group.rotation.x, group.rotation.y, group.rotation.z];

        anim.apply('vis-rot', group, 1.7);
        const rotB = rotors.map((r) => [r.rotation.x, r.rotation.y, r.rotation.z]);
        const rootRotB = [group.rotation.x, group.rotation.y, group.rotation.z];

        const moved = rotA.some((a, i) => a.some((v, k) => Math.abs(v - rotB[i][k]) > 1e-3));
        assert.equal(moved, true, `Expected rotor to spin on ${concept}`);
        assert.deepEqual(rootRotA, rootRotB, `Expected housing/tower of ${concept} to stay stationary`);

        anim.stop('vis-rot', group);
        anim.apply('vis-rot', group, 3.0);
        for (const r of rotors) {
          assert.equal(r.rotation.z, 0);
        }
        assertAllFiniteTransforms(group, concept);
        disposeObject3D(group, true);
      }
    });

    it('illuminates electric bulb, desk lamp & candle on glow and hides candle flame / restores emissives on stop', () => {
      for (const concept of ['electric bulb', 'desk lamp', 'candle']) {
        assert.equal(isProceduralConcept(concept), true, `Expected ${concept} to have procedural builder`);
        const { group } = buildProceduralModel(concept);

        const anim = new AnimationEngine();
        anim.registerBasePose('vis-light', group);
        anim.start(
          'vis-light',
          {
            type: 'glow',
            speed: 1,
            direction: 1,
            intensity: 1,
            transition_seconds: 0,
            axis: 'y',
            distance: 0,
            loop: true,
          },
          { nowSec: 0 }
        );

        anim.apply('vis-light', group, 0.8);
        let maxEmissiveOn = 0;
        const flameNodes: THREE.Object3D[] = [];
        group.traverse((n) => {
          if (n.userData?.animRole === 'flame' || /flame/i.test(n.name)) {
            flameNodes.push(n);
          }
          const mesh = n as THREE.Mesh;
          if (mesh.isMesh && mesh.material) {
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
            for (const m of mats) {
              const std = m as THREE.MeshStandardMaterial;
              if (typeof std.emissiveIntensity === 'number') {
                maxEmissiveOn = Math.max(maxEmissiveOn, std.emissiveIntensity);
              }
            }
          }
        });
        assert.ok(maxEmissiveOn > 0.4, `Expected warm emissive glow on ${concept}, got ${maxEmissiveOn}`);
        if (concept === 'candle') {
          assert.ok(flameNodes.length >= 1, 'Expected candle flame node');
          assert.ok(flameNodes.some((f) => f.visible === true));
        }

        anim.stop('vis-light', group);
        anim.apply('vis-light', group, 1.5);
        let maxEmissiveOff = 0;
        group.traverse((n) => {
          const mesh = n as THREE.Mesh;
          if (mesh.isMesh && mesh.material) {
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
            for (const m of mats) {
              const std = m as THREE.MeshStandardMaterial;
              if (typeof std.emissiveIntensity === 'number') {
                maxEmissiveOff = Math.max(maxEmissiveOff, std.emissiveIntensity);
              }
            }
          }
        });
        assert.equal(maxEmissiveOff, 0, `Expected emissives restored to 0 on stop for ${concept}`);
        if (concept === 'candle') {
          assert.ok(flameNodes.every((f) => f.visible === false), 'Expected candle flame hidden when turned off');
        }

        disposeObject3D(group, true);
      }
    });

    it('articulates cat tail/head/ears on play and restores base poses on stop', () => {
      const { group } = buildProceduralModel('cat');
      const anim = new AnimationEngine();
      anim.registerBasePose('vis-cat', group);

      const articulated: THREE.Object3D[] = [];
      group.traverse((n) => {
        if (['tail', 'head', 'ear'].includes(String(n.userData?.animRole))) {
          articulated.push(n);
        }
      });
      assert.ok(articulated.length >= 3, 'Expected head, ear, and tail articulated subparts on cat');

      anim.start(
        'vis-cat',
        {
          type: 'play',
          speed: 1,
          direction: 1,
          intensity: 1,
          transition_seconds: 0,
          axis: 'y',
          distance: 0,
          loop: true,
        },
        { nowSec: 0 }
      );

      anim.apply('vis-cat', group, 0.35);
      const p1 = articulated.map((n) => n.rotation.toArray());
      anim.apply('vis-cat', group, 1.15);
      const p2 = articulated.map((n) => n.rotation.toArray());

      const anyMoved = p1.some((a, i) => a.some((v, k) => Math.abs((v as number) - (p2[i][k] as number)) > 1e-3));
      assert.equal(anyMoved, true, 'Expected cat tail/head/ears to move during play');

      anim.stop('vis-cat', group);
      anim.apply('vis-cat', group, 2.0);
      const pStopped1 = articulated.map((n) => n.rotation.toArray());
      anim.apply('vis-cat', group, 3.0);
      const pStopped2 = articulated.map((n) => n.rotation.toArray());
      assert.deepEqual(pStopped1, pStopped2);
      disposeObject3D(group, true);
    });

    it('renders 2D fallback sketches for apple and all R3 concepts without WebGL errors', () => {
      enableCanvas2d = true;
      let rafCallback: FrameRequestCallback | null = null;
      globalThis.requestAnimationFrame = (cb: FrameRequestCallback) => {
        if (!rafCallback) rafCallback = cb;
        return 1;
      };

      try {
        const concepts = [
          'apple',
          'electric bulb',
          'electric motor',
          'wind turbine',
          'fan',
          'desk lamp',
          'candle',
          'cat',
        ];
        for (const concept of concepts) {
          rafCallback = null;
          const stage = new MockElement('div', false) as unknown as HTMLElement;
          const scene3d = new MirrorScene3D(stage, { catalog });
          const canvasEl = scene3d.canvas as unknown as MockElement;
          assert.ok(canvasEl.mock2d, 'Expected 2D fallback context when WebGL unavailable');

          scene3d.applyVisualPlan({
            event_id: `evt-${concept}`,
            timestamp: 1000,
            action: 'CREATE',
            visual_id: `vis-${concept}`,
            concept,
            representation: { type: '3d', description: concept },
            animation: {
              type: concept === 'cat' ? 'play' : concept === 'electric bulb' || concept === 'desk lamp' || concept === 'candle' ? 'glow' : 'operate',
              speed: 1,
              direction: 1,
              intensity: 1,
              transition_seconds: 0,
              axis: 'y',
              distance: 0,
              loop: true,
            },
            reason: '2D fallback render check',
          });

          assert.ok(rafCallback, 'Expected animation frame callback registered');
          (rafCallback as FrameRequestCallback)(16);
          assert.ok(
            canvasEl.mock2d.ops.calls.length > 2,
            `Expected 2D fallback drawing calls for ${concept}`
          );
          scene3d.destroy();
        }
      } finally {
        enableCanvas2d = false;
        globalThis.requestAnimationFrame = () => 1;
      }
    });

    it('post-load GLB articulation enriches cloned GLB instances for wind turbine without mutating cached template', async () => {
      const template = new THREE.Group();
      const tower = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.15, 2), new THREE.MeshStandardMaterial());
      tower.name = 'tower';
      const nacelle = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.2, 0.5), new THREE.MeshStandardMaterial());
      nacelle.name = 'nacelle';
      nacelle.position.set(0, 1.25, 0);
      const hub = new THREE.Mesh(new THREE.SphereGeometry(0.12), new THREE.MeshStandardMaterial());
      hub.name = 'hub';
      hub.position.set(0, 1.25, 0.35);
      const blade0 = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.8, 0.02), new THREE.MeshStandardMaterial());
      blade0.name = 'blade_0';
      blade0.position.set(0, 1.65, 0.35);
      template.add(tower, nacelle, hub, blade0);

      const container = new MockElement('div') as unknown as HTMLElement;
      const scene3d = new MirrorScene3D(container, {
        catalog,
        loadGltfFn: async () => template,
      });

      scene3d.applyVisualPlan({
        event_id: 'evt-wt',
        timestamp: 1000,
        action: 'CREATE',
        visual_id: 'vis-wt',
        concept: 'wind turbine',
        representation: { type: '3d', description: 'wind turbine' },
        animation: {
          type: 'operate',
          speed: 1,
          direction: 1,
          intensity: 1,
          transition_seconds: 0,
          axis: 'z',
          distance: 0,
          loop: true,
        },
        reason: 'GLB articulation test',
      });

      await new Promise((r) => setTimeout(r, 15));

      // Template must remain unmutated (flat children: tower, nacelle, hub, blade_0)
      assert.equal(template.children.length, 4);
      assert.equal(template.children.some((c) => c.name === 'rotor_pivot'), false);

      const internal = scene3d as unknown as {
        activeObjectWrapper: THREE.Group | null;
        animationEngine: AnimationEngine;
      };
      assert.ok(internal.activeObjectWrapper);
      let rotorPivot: THREE.Object3D | null = null;
      internal.activeObjectWrapper.traverse((o) => {
        if (o.userData?.animRole === 'rotor' || o.name === 'rotor_pivot') {
          rotorPivot = o;
        }
      });
      assert.ok(rotorPivot, 'Expected cloned GLB wind turbine to gain a rotor pivot');
      assertAllFiniteTransforms(internal.activeObjectWrapper, 'glb_wind_turbine');

      scene3d.destroy();
    });
  });

  describe('Size Changes, Scale Preservation & Extended Animations', () => {
    it('scales visual up/down and preserves scale across subsequent color updates', () => {
      const pipeline = new MagicMirrorPipeline(catalog);
      const created = pipeline.processText('create a red apple');
      assert.equal(created.plan.action, 'CREATE');
      const id = created.plan.visual_id!;

      const bigger = pipeline.processText('make it bigger');
      assert.equal(bigger.plan.action, 'UPDATE');
      assert.equal(bigger.plan.visual_id, id);
      const bigScale = bigger.plan.spatial?.scale ?? 1;
      assert.ok(bigScale > 1.0, `Expected bigger scale > 1.0, got ${bigScale}`);

      const recolored = pipeline.processText('change its color to green');
      assert.equal(recolored.plan.action, 'UPDATE');
      assert.equal(recolored.plan.visual_id, id);
      assert.ok(recolored.plan.semantic_state?.properties.includes('color:green'));
      assert.equal(recolored.plan.spatial?.scale, bigScale, 'Color update must preserve scale');

      const smaller = pipeline.processText('make it smaller');
      assert.equal(smaller.plan.action, 'UPDATE');
      assert.ok((smaller.plan.spatial?.scale ?? bigScale) < bigScale);
    });

    it('parses and executes glow, float, jump, wobble, breathe, play with finite transforms', () => {
      const anims = ['glow', 'float', 'jump', 'wobble', 'breathe', 'play'] as const;
      const animEngine = new AnimationEngine();
      const { group } = buildProceduralModel('cat');
      animEngine.registerBasePose('vis-ext', group);

      for (const animType of anims) {
        const pipeline = new MagicMirrorPipeline(catalog);
        pipeline.processText('show me a cat');
        const step = pipeline.processText(`make it ${animType}`);
        assert.equal(step.plan.action, 'ANIMATE', `Expected ANIMATE for "make it ${animType}"`);
        assert.equal(normalizeAnimType(step.plan.animation?.type), animType);

        animEngine.start('vis-ext', step.plan.animation!, { nowSec: 0 });
        for (const t of [0.0, 0.4, 1.2, 2.7]) {
          animEngine.apply('vis-ext', group, t);
          assertAllFiniteTransforms(group, animType);
        }
      }

      disposeObject3D(group, true);
    });
  });

  describe('Gate 1 & Gate 2 Permanent Regression Tests', () => {
    function resolveAssetFile(relFile: string): string {
      const candidates = [
        path.resolve(__dirname, '../../../assets/models', relFile),
        path.resolve(__dirname, '../../public/assets/models', relFile),
      ];
      for (const candidate of candidates) {
        if (fs.existsSync(candidate)) return candidate;
      }
      throw new Error(`Could not locate GLB ${relFile} in ${candidates.join(', ')}`);
    }

    function getWorldY(obj: THREE.Object3D): THREE.Vector3 {
      return new THREE.Vector3(0, 1, 0).transformDirection(obj.matrixWorld).normalize();
    }

    function findByName(root: THREE.Object3D, target: string): THREE.Object3D | null {
      let found: THREE.Object3D | null = null;
      const lower = target.toLowerCase();
      root.traverse((obj) => {
        if (!found && obj.name.toLowerCase() === lower) found = obj;
      });
      return found;
    }

    it('real GLBs (electric_motor, fan, desk_lamp, cat) articulate coaxially with finite transforms', async () => {
      const loader = new GLTFLoader();
      const specs: Array<{
        concept: string;
        file: string;
        anim: 'operate' | 'glow' | 'play';
        refNode?: string;
        coaxialNodes?: string[];
      }> = [
        {
          concept: 'electric motor',
          file: 'engineering/electric_motor.glb',
          anim: 'operate',
          refNode: 'stator',
          coaxialNodes: ['rotor_pivot', 'shaft'],
        },
        {
          concept: 'fan',
          file: 'everyday/fan.glb',
          anim: 'operate',
          refNode: 'cage',
          coaxialNodes: ['rotor_pivot'],
        },
        {
          concept: 'desk lamp',
          file: 'everyday/desk_lamp.glb',
          anim: 'glow',
        },
        {
          concept: 'cat',
          file: 'animals/cat.glb',
          anim: 'play',
        },
      ];

      for (const spec of specs) {
        const glbPath = resolveAssetFile(spec.file);
        const buf = fs.readFileSync(glbPath);
        const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
        const gltf = await loader.parseAsync(ab, '');
        const root = gltf.scene;

        articulateLoadedModel(spec.concept, root);

        const animEngine = new AnimationEngine();
        animEngine.registerBasePose(`vis-glb-${spec.concept}`, root);
        animEngine.start(
          `vis-glb-${spec.concept}`,
          {
            type: spec.anim,
            speed: 1,
            direction: 1,
            intensity: 1,
            transition_seconds: 0,
            axis: 'y',
            distance: 0,
            loop: true,
          },
          { nowSec: 0 }
        );

        for (const t of [0.0, 0.5, 1.8]) {
          animEngine.apply(`vis-glb-${spec.concept}`, root, t);
          root.updateMatrixWorld(true);
          assertAllFiniteTransforms(root, `${spec.concept}@t=${t}`);

          if (spec.refNode && spec.coaxialNodes) {
            const refObj = findByName(root, spec.refNode);
            assert.ok(refObj, `Expected ${spec.refNode} in ${spec.file}`);
            const refY = getWorldY(refObj);
            for (const cName of spec.coaxialNodes) {
              const childObj = findByName(root, cName);
              assert.ok(childObj, `Expected ${cName} in articulated ${spec.file}`);
              const childY = getWorldY(childObj);
              const dot = Math.abs(refY.dot(childY));
              assert.ok(
                dot > 0.999,
                `Expected ${spec.concept} ${spec.refNode} and ${cName} worldY coaxial (dot > 0.999), got ${dot} at t=${t}`
              );
            }
          }
        }

        if (spec.anim === 'glow') {
          let maxEmissive = 0;
          root.traverse((o) => {
            const mesh = o as THREE.Mesh;
            if (mesh.isMesh && mesh.material) {
              const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
              for (const m of mats) {
                const std = m as THREE.MeshStandardMaterial;
                if (typeof std.emissiveIntensity === 'number') {
                  maxEmissive = Math.max(maxEmissive, std.emissiveIntensity);
                }
              }
            }
          });
          assert.ok(maxEmissive > 0.4, `Expected glow emissive on real GLB ${spec.file}`);
        }

        disposeObject3D(root, true);
      }
    });

    it('handles named speed modifiers ("make the windmill faster"/"slower") and deictic "Make it rotate faster" safely', () => {
      // Idle guards
      for (const idlePhrase of [
        'make the windmill faster',
        'make the wind turbine slower',
        'Make it rotate faster',
      ]) {
        const idlePipeline = new MagicMirrorPipeline(catalog);
        const step = idlePipeline.processText(idlePhrase);
        assert.equal(step.plan.action, 'NONE', `Expected NONE when idle for "${idlePhrase}"`);
        assert.equal(idlePipeline.fusionEngine.getActiveVisual(), null);
      }

      // Active wind turbine
      const pipeline = new MagicMirrorPipeline(catalog);
      const created = pipeline.processText('show me a wind turbine');
      assert.equal(created.plan.action, 'CREATE');
      const vid = created.plan.visual_id!;

      const faster = pipeline.processText('make the windmill faster');
      assert.equal(faster.plan.action, 'ANIMATE');
      assert.equal(faster.plan.visual_id, vid);
      assert.ok((faster.plan.animation?.speed ?? 1) > 1.0);

      const slower = pipeline.processText('make the wind turbine slower');
      assert.equal(slower.plan.action, 'ANIMATE');
      assert.equal(slower.plan.visual_id, vid);
      assert.ok((slower.plan.animation?.speed ?? 99) < (faster.plan.animation?.speed ?? 0));

      const rotFaster = pipeline.processText('Make it rotate faster');
      assert.equal(rotFaster.plan.action, 'ANIMATE');
      assert.equal(rotFaster.plan.visual_id, vid);
      assert.equal(normalizeAnimType(rotFaster.plan.animation?.type), 'rotate');
      assert.ok((rotFaster.plan.animation?.speed ?? 1) > (slower.plan.animation?.speed ?? 0));
    });

    it('uses word boundaries for animation keywords so display/rocket/grasshopper/waterfall/spinal cord keep animation === null', () => {
      const noAnimPhrases = [
        'display dog',
        'display apple',
        'display electric bulb',
        'create a rocket',
        'show me a grasshopper',
        'create a waterfall',
        'show me a spinal cord',
      ];
      for (const phrase of noAnimPhrases) {
        const pipeline = new MagicMirrorPipeline(catalog);
        const step = pipeline.processText(phrase);
        assert.equal(step.plan.action, 'CREATE', `Expected CREATE for "${phrase}"`);
        assert.equal(
          step.plan.animation ?? null,
          null,
          `Expected animation === null for "${phrase}", got ${JSON.stringify(step.plan.animation)}`
        );
      }

      // Explicit animation verb still triggers animation
      const spinPipeline = new MagicMirrorPipeline(catalog);
      const spinStep = spinPipeline.processText('spin a dog');
      assert.equal(spinStep.plan.action, 'CREATE');
      assert.equal(normalizeAnimType(spinStep.plan.animation?.type), 'spin');

      // Follow-up display commands update cleanly instead of hijacking to ANIMATE
      const updatePipeline = new MagicMirrorPipeline(catalog);
      const d1 = updatePipeline.processText('display dog');
      assert.equal(d1.plan.action, 'CREATE');
      const d2 = updatePipeline.processText('display red dog');
      assert.equal(d2.plan.action, 'UPDATE');
      assert.equal(d2.plan.visual_id, d1.plan.visual_id);
      assert.ok(d2.plan.semantic_state?.properties.includes('color:red'));

      const appleSwitch = updatePipeline.processText('display red apple');
      assert.equal(appleSwitch.plan.action, 'CREATE');
      assert.equal(appleSwitch.plan.concept, 'apple');
      assert.equal(appleSwitch.plan.animation ?? null, null);
    });
  });
});
