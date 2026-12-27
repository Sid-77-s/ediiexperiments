import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type {
  AnimationInfo,
  BackendVisualOpportunity,
  CatalogModelEntry,
  InteractionMode,
  MirrorTheme,
  SpatialInfo,
  VisualPlan,
} from '../types/mirror.js';
import { AnimationEngine, normalizeAnimType } from './animationEngine.js';
import { buildProceduralModel } from './proceduralModels.js';

export type SceneAnchorMode = 'auto' | 'hand' | 'pointing' | 'desk';

const MAX_GLB_CACHE_SIZE = 15;

const TEXTURE_PROP_KEYS = [
  'map',
  'normalMap',
  'roughnessMap',
  'metalnessMap',
  'emissiveMap',
  'aoMap',
  'alphaMap',
  'bumpMap',
  'displacementMap',
  'envMap',
  'lightMap',
] as const;

interface MaterialBaseSnapshot {
  material: THREE.Material;
  colorHex: number | null;
  vertexColors: boolean;
  emissiveHex: number | null;
  emissiveIntensity: number;
}

function nowPerfMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

export function disposeMaterialResources(
  material: THREE.Material,
  disposeTextures = true
): void {
  if (disposeTextures) {
    const rec = material as unknown as Record<string, unknown>;
    for (const key of TEXTURE_PROP_KEYS) {
      const tex = rec[key];
      if (tex && typeof (tex as THREE.Texture).dispose === 'function') {
        (tex as THREE.Texture).dispose();
      }
    }
  }
  material.dispose();
}

export function disposeObject3D(root: THREE.Object3D, disposeTextures = true): void {
  const disposedGeos = new Set<THREE.BufferGeometry>();
  const disposedMats = new Set<THREE.Material>();

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry && !disposedGeos.has(mesh.geometry)) {
      disposedGeos.add(mesh.geometry);
      mesh.geometry.dispose();
    }

    const activeMats = mesh.material
      ? Array.isArray(mesh.material)
        ? mesh.material
        : [mesh.material]
      : [];
    for (const m of activeMats) {
      if (m && !disposedMats.has(m)) {
        disposedMats.add(m);
        disposeMaterialResources(m, disposeTextures);
      }
    }

    const baseSnapshots = mesh.userData?.baseMaterialSnapshots as
      | MaterialBaseSnapshot[]
      | undefined;
    if (Array.isArray(baseSnapshots)) {
      for (const snap of baseSnapshots) {
        if (snap.material && !disposedMats.has(snap.material)) {
          disposedMats.add(snap.material);
          disposeMaterialResources(snap.material, disposeTextures);
        }
      }
      delete mesh.userData.baseMaterialSnapshots;
    }
  });
}

function cloneTemplateWithOwnedGeometriesAndMaterials(
  template: THREE.Object3D
): THREE.Group {
  const cloned = template.clone(true) as THREE.Group;
  cloned.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    if (mesh.geometry) {
      mesh.geometry = mesh.geometry.clone();
    }
    if (mesh.material) {
      mesh.material = Array.isArray(mesh.material)
        ? mesh.material.map((m) => m.clone())
        : mesh.material.clone();
    }
  });
  return cloned;
}

const COLOR_HEX_MAP: Record<string, number> = {
  red: 0xef4444,
  blue: 0x3b82f6,
  green: 0x22c55e,
  yellow: 0xfacc15,
  black: 0x1e293b,
  white: 0xf8fafc,
  orange: 0xf97316,
  purple: 0xa855f7,
  pink: 0xec4899,
  brown: 0x92400e,
  gray: 0x64748b,
  grey: 0x64748b,
};

const COLOR_CSS_MAP: Record<string, string> = {
  red: '#ef4444',
  blue: '#3b82f6',
  green: '#22c55e',
  yellow: '#facc15',
  black: '#1e293b',
  white: '#f8fafc',
  orange: '#f97316',
  purple: '#a855f7',
  pink: '#ec4899',
  brown: '#92400e',
  gray: '#64748b',
  grey: '#64748b',
};

const SHORT_CONCEPT_ALIASES: Record<string, string> = {
  motor: 'electric motor',
  lamp: 'desk lamp',
  'ceiling fan': 'fan',
  windmill: 'wind turbine',
  'wind mill': 'wind turbine',
};

function findNodeByName(root: THREE.Object3D, name: string): THREE.Object3D | null {
  let found: THREE.Object3D | null = null;
  root.traverse((obj) => {
    if (!found && obj.name === name) {
      found = obj;
    }
  });
  return found;
}

export function articulateLoadedModel(concept: string, root: THREE.Object3D): void {
  let meshCount = 0;
  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) meshCount += 1;
  });
  // Safely skip minimal/1-mesh mocked GLBs (e.g. LRU cache tests)
  if (meshCount <= 1) return;

  const lower = concept.trim().toLowerCase().replace(/_/g, ' ');
  const canon = SHORT_CONCEPT_ALIASES[lower] ?? lower;

  if (canon === 'wind turbine' || lower.includes('wind turbine') || lower.includes('windmill')) {
    const hub = findNodeByName(root, 'hub');
    const blades = ['blade_0', 'blade_1', 'blade_2']
      .map((n) => findNodeByName(root, n))
      .filter((b): b is THREE.Object3D => b !== null);
    if (hub && blades.length > 0) {
      const parent = hub.parent ?? root;
      const rotorPivot = new THREE.Group();
      rotorPivot.name = 'rotor_pivot';
      rotorPivot.userData.animRole = 'rotor';
      rotorPivot.userData.spinAxis = 'z';
      rotorPivot.position.copy(hub.position);
      parent.add(rotorPivot);
      root.updateMatrixWorld(true);
      rotorPivot.attach(hub);
      for (const blade of blades) {
        rotorPivot.attach(blade);
      }
    }
    return;
  }

  if (canon === 'electric motor' || lower.includes('electric motor') || lower === 'motor') {
    const shaft = findNodeByName(root, 'shaft');
    const jbox = findNodeByName(root, 'jbox');
    if (shaft) {
      root.updateMatrixWorld(true);
      const parent = shaft.parent ?? root;
      const shaftWorldPos = new THREE.Vector3();
      shaft.getWorldPosition(shaftWorldPos);
      const shaftWorldY = new THREE.Vector3(0, 1, 0)
        .transformDirection(shaft.matrixWorld)
        .normalize();
      const parentWorldQuat = new THREE.Quaternion();
      parent.getWorldQuaternion(parentWorldQuat);
      const localAxisY = shaftWorldY
        .clone()
        .applyQuaternion(parentWorldQuat.clone().invert())
        .normalize();
      const localPos = parent.worldToLocal(shaftWorldPos.clone());

      const rotorPivot = new THREE.Group();
      rotorPivot.name = 'rotor_pivot';
      rotorPivot.userData.animRole = 'rotor';
      rotorPivot.userData.spinAxis = 'y';
      rotorPivot.position.copy(localPos);
      rotorPivot.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), localAxisY);
      parent.add(rotorPivot);

      shaft.removeFromParent();
      shaft.position.set(0, 0, 0);
      shaft.quaternion.identity();
      shaft.scale.set(1, 1, 1);
      shaft.userData.skipColorTint = true;
      rotorPivot.add(shaft);

      // Attach visible pulley/fan wheel at end of shaft so rotation is clearly visible
      const wheelMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        metalness: 0.55,
        roughness: 0.35,
      });
      const hubDisc = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 0.06, 16), wheelMat);
      hubDisc.position.set(0, 0.62, 0);
      hubDisc.userData.skipColorTint = true;
      rotorPivot.add(hubDisc);

      const vaneA = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.04, 0.04), wheelMat);
      vaneA.position.set(0, 0.62, 0);
      vaneA.userData.skipColorTint = true;
      rotorPivot.add(vaneA);

      const vaneB = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, 0.34), wheelMat);
      vaneB.position.set(0, 0.62, 0);
      vaneB.userData.skipColorTint = true;
      rotorPivot.add(vaneB);
    }
    if (jbox) {
      jbox.userData.skipColorTint = true;
      const led = new THREE.Mesh(
        new THREE.SphereGeometry(0.045, 10, 8),
        new THREE.MeshStandardMaterial({
          color: 0x166534,
          emissive: 0x000000,
          emissiveIntensity: 0,
          roughness: 0.25,
        })
      );
      led.name = 'motor_indicator_led';
      led.position.set(0, 0.12, 0.08);
      led.userData.glowRole = 'indicator';
      led.userData.skipColorTint = true;
      jbox.add(led);
    }
    return;
  }

  if (canon === 'fan' || lower.includes('fan')) {
    const cage = findNodeByName(root, 'cage');
    const blade = findNodeByName(root, 'blade');
    if (cage && blade) {
      root.updateMatrixWorld(true);
      cage.userData.skipColorTint = true;
      const parent = blade.parent ?? root;
      const cageWorldPos = new THREE.Vector3();
      cage.getWorldPosition(cageWorldPos);
      const cageWorldY = new THREE.Vector3(0, 1, 0)
        .transformDirection(cage.matrixWorld)
        .normalize();
      const parentWorldQuat = new THREE.Quaternion();
      parent.getWorldQuaternion(parentWorldQuat);
      const localAxisY = cageWorldY
        .clone()
        .applyQuaternion(parentWorldQuat.clone().invert())
        .normalize();
      const localPos = parent.worldToLocal(cageWorldPos.clone());

      const rotorPivot = new THREE.Group();
      rotorPivot.name = 'rotor_pivot';
      rotorPivot.userData.animRole = 'rotor';
      rotorPivot.userData.spinAxis = 'y';
      rotorPivot.position.copy(localPos);
      rotorPivot.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), localAxisY);
      parent.add(rotorPivot);

      blade.removeFromParent();
      blade.position.set(0, 0, 0);
      blade.quaternion.identity();
      blade.scale.set(1, 1, 1);
      rotorPivot.add(blade);

      const bladeMesh = blade as THREE.Mesh;
      const bladeMat = bladeMesh.material
        ? (Array.isArray(bladeMesh.material) ? bladeMesh.material[0] : bladeMesh.material).clone()
        : new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.35 });
      const crossBlade = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.02, 0.75), bladeMat);
      crossBlade.name = 'fan_cross_blade';
      rotorPivot.add(crossBlade);

      const hubCap = new THREE.Mesh(
        new THREE.CylinderGeometry(0.08, 0.08, 0.06, 12),
        new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.6, roughness: 0.3 })
      );
      hubCap.userData.skipColorTint = true;
      rotorPivot.add(hubCap);
    }
    return;
  }

  if (canon === 'desk lamp' || lower.includes('desk lamp') || lower === 'lamp') {
    const shade = findNodeByName(root, 'shade');
    const stem = findNodeByName(root, 'stem');
    if (stem) {
      stem.userData.skipColorTint = true;
    }
    if (shade) {
      shade.userData.glowRole = 'glass';
      const innerBulb = new THREE.Mesh(
        new THREE.SphereGeometry(0.11, 14, 12),
        new THREE.MeshStandardMaterial({
          color: 0xfef3c7,
          emissive: 0x000000,
          emissiveIntensity: 0,
          roughness: 0.25,
        })
      );
      innerBulb.name = 'lamp_inner_bulb';
      innerBulb.position.set(0, -0.06, 0);
      innerBulb.userData.glowRole = 'filament';
      innerBulb.userData.skipColorTint = true;
      shade.add(innerBulb);
    }
    return;
  }

  if (canon === 'cat' || lower === 'cat' || lower === 'kitty' || lower === 'kitten') {
    const head = findNodeByName(root, 'head');
    const earL = findNodeByName(root, 'ear_l');
    const earR = findNodeByName(root, 'ear_r');
    const tail = findNodeByName(root, 'tail');
    root.updateMatrixWorld(true);
    if (head) {
      head.userData.animRole = 'head';
      if (earL) {
        earL.userData.animRole = 'ear';
        head.attach(earL);
      }
      if (earR) {
        earR.userData.animRole = 'ear';
        head.attach(earR);
      }
    }
    if (tail) {
      const parent = tail.parent ?? root;
      const tailPivot = new THREE.Group();
      tailPivot.name = 'cat_tail_p0';
      tailPivot.userData.animRole = 'tail';
      tailPivot.position.set(0, 0.14, -0.45);
      parent.add(tailPivot);
      root.updateMatrixWorld(true);
      tailPivot.attach(tail);
    }
    return;
  }

  if (canon === 'dog' || lower === 'dog' || lower === 'puppy') {
    const head = findNodeByName(root, 'head');
    const snout = findNodeByName(root, 'snout');
    const tail = findNodeByName(root, 'tail');
    root.updateMatrixWorld(true);
    if (head) {
      head.userData.animRole = 'head';
      if (snout) {
        head.attach(snout);
      }
    }
    if (tail) {
      const parent = tail.parent ?? root;
      const tailPivot = new THREE.Group();
      tailPivot.name = 'dog_tail_p0';
      tailPivot.userData.animRole = 'tail';
      tailPivot.position.set(0, 0.18, -0.55);
      parent.add(tailPivot);
      root.updateMatrixWorld(true);
      tailPivot.attach(tail);
    }
  }
}

export function formatConceptBadgeText(concept: string): string {
  const cleaned = concept.trim();
  if (!cleaned) return 'Concept';
  return cleaned
    .split(/\s+/)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

function normalizeLookupKey(value: string): string {
  return value
    .toLowerCase()
    .replace(/[^\w\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export class MirrorScene3D {
  private container: HTMLElement;
  readonly canvas: HTMLCanvasElement;
  private opportunityBoxEl: HTMLDivElement;
  private opportunityBadgeEl: HTMLDivElement;

  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private controls: OrbitControls | null = null;
  private gltfLoader: GLTFLoader | null = null;
  private fallbackCtx: CanvasRenderingContext2D | null = null;
  private isWebGL = false;

  private catalog: CatalogModelEntry[] = [];
  private exactCatalog = new Map<string, CatalogModelEntry>();
  private aliasCatalog = new Map<string, CatalogModelEntry>();

  private animationEngine = new AnimationEngine();
  private activeAnchorGroup: THREE.Group | null = null;
  private activeObjectWrapper: THREE.Group | null = null;
  private activeIsCachedTemplate = false;
  private internalAnimFn: ((t: number) => void) | null = null;
  private glbTemplateCache = new Map<string, THREE.Object3D>();
  private loadGltfFn?: (url: string) => Promise<THREE.Object3D>;

  private loadSeq = 0;
  private activeVisualId: string | null = null;
  private activeConcept: string | null = null;
  private activeColor: string | null = null;
  private activeSpatial: SpatialInfo | null = null;
  private activeAnimation: AnimationInfo | null = null;
  private activeIsSteelBall = false;
  private liveOpportunity: BackendVisualOpportunity | null = null;
  private theme: MirrorTheme = 'daylight';
  private interactionMode: InteractionMode = 'interact3d';
  private isUserOrbiting = false;
  private disposed = false;

  private cssWidth = 640;
  private cssHeight = 400;
  private rafId: number | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private startPerfMs = nowPerfMs();
  private showOpportunityBox = false;

  private onPointingSpotSelected?: (nx: number, ny: number) => void;
  private pointerDownPos: { x: number; y: number } | null = null;

  constructor(
    container: HTMLElement,
    options: {
      catalog?: CatalogModelEntry[];
      onPointingSpotSelected?: (nx: number, ny: number) => void;
      loadGltfFn?: (url: string) => Promise<THREE.Object3D>;
      showOpportunityBox?: boolean;
    } = {}
  ) {
    this.container = container;
    this.onPointingSpotSelected = options.onPointingSpotSelected;
    this.loadGltfFn = options.loadGltfFn;
    this.showOpportunityBox = Boolean(options.showOpportunityBox);

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'mirror-3d-canvas';
    this.canvas.setAttribute('aria-label', '3D Concept Viewport');
    this.canvas.style.pointerEvents = 'auto';

    // Visual Opportunity bounding box (hidden by default) & detached top-right concept badge
    this.opportunityBoxEl = document.createElement('div');
    this.opportunityBoxEl.className = 'opportunity-box is-hidden';
    this.opportunityBoxEl.setAttribute('aria-hidden', 'true');

    this.opportunityBadgeEl = document.createElement('div');
    this.opportunityBadgeEl.className = 'opportunity-badge is-hidden';
    this.opportunityBadgeEl.setAttribute('data-testid', 'opportunity-badge');
    this.opportunityBadgeEl.textContent = '';

    this.container.appendChild(this.canvas);
    this.container.appendChild(this.opportunityBoxEl);
    this.container.appendChild(this.opportunityBadgeEl);

    if (options.catalog) {
      this.setCatalog(options.catalog);
    }

    this.initRenderer();
    this.bindStagePointerEvents();
    this.resize();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.container);
    }

    this.startLoop();
  }

  private initRenderer(): void {
    const glOpts: WebGLContextAttributes = {
      alpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
    };

    let gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
    if (typeof this.canvas.getContext === 'function') {
      try {
        gl =
          (this.canvas.getContext('webgl2', glOpts) as WebGL2RenderingContext | null) ||
          (this.canvas.getContext('webgl', glOpts) as WebGLRenderingContext | null);
      } catch {
        gl = null;
      }
    }

    if (gl) {
      try {
        this.renderer = new THREE.WebGLRenderer({
          canvas: this.canvas,
          context: gl,
          alpha: true,
          antialias: true,
          preserveDrawingBuffer: true,
        });
        this.renderer.setClearColor(0x000000, 0);
        this.renderer.outputColorSpace = THREE.SRGBColorSpace;
        this.isWebGL = true;

        this.scene = new THREE.Scene();
        this.activeAnchorGroup = new THREE.Group();
        this.activeAnchorGroup.name = 'active-anchor-group';
        this.scene.add(this.activeAnchorGroup);

        this.camera = new THREE.PerspectiveCamera(42, 16 / 10, 0.1, 100);
        this.camera.position.set(0, 0, 4.6);
        this.camera.lookAt(0, 0, 0);

        // Key + Rim + Ambient lighting
        const ambient = new THREE.AmbientLight(0xffffff, 1.05);
        const keyLight = new THREE.DirectionalLight(0xfffbeb, 1.65);
        keyLight.position.set(3.2, 4.5, 4.2);
        const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.95);
        rimLight.position.set(-3.5, 2.2, -3.0);
        const fillLight = new THREE.HemisphereLight(0xf8fafc, 0x334155, 0.55);
        this.scene.add(ambient, keyLight, rimLight, fillLight);

        this.controls = new OrbitControls(this.camera, this.canvas);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.08;
        this.controls.enablePan = false;
        this.controls.minDistance = 2.2;
        this.controls.maxDistance = 8.5;
        this.controls.enabled = this.interactionMode === 'interact3d';
        this.controls.addEventListener('start', () => {
          this.isUserOrbiting = true;
        });
        this.controls.addEventListener('end', () => {
          this.isUserOrbiting = false;
        });

        this.gltfLoader = new GLTFLoader();
        return;
      } catch {
        this.renderer = null;
        this.isWebGL = false;
      }
    }

    // 2D Canvas Isometric/Sketch Fallback when WebGL is unavailable (zero console errors)
    this.isWebGL = false;
    if (this.loadGltfFn) {
      this.scene = new THREE.Scene();
      this.activeAnchorGroup = new THREE.Group();
      this.activeAnchorGroup.name = 'active-anchor-group';
      this.scene.add(this.activeAnchorGroup);
    }
    if (typeof this.canvas.getContext === 'function') {
      try {
        this.fallbackCtx = this.canvas.getContext('2d');
      } catch {
        this.fallbackCtx = null;
      }
    }
  }

  private bindStagePointerEvents(): void {
    this.canvas.addEventListener('pointerdown', (ev) => {
      if (ev.button !== 0) return;
      this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
    });
    this.canvas.addEventListener('pointerup', (ev) => {
      if (this.interactionMode !== 'interact3d' || !this.pointerDownPos) return;
      const dx = ev.clientX - this.pointerDownPos.x;
      const dy = ev.clientY - this.pointerDownPos.y;
      this.pointerDownPos = null;
      // Treat short click (not orbit drag) as pointing target reposition
      if (Math.hypot(dx, dy) < 6 && this.onPointingSpotSelected) {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const rawNx = (ev.clientX - rect.left) / rect.width;
          const rawNy = (ev.clientY - rect.top) / rect.height;
          const nx = Math.max(0.05, Math.min(0.95, rawNx));
          const ny = Math.max(0.05, Math.min(0.95, rawNy));
          this.onPointingSpotSelected(nx, ny);
        }
      }
    });
  }

  setCatalog(catalog: CatalogModelEntry[]): void {
    this.catalog = catalog;
    this.exactCatalog.clear();
    this.aliasCatalog.clear();
    for (const entry of catalog) {
      const k = normalizeLookupKey(entry.name);
      if (k) this.exactCatalog.set(k, entry);
      for (const alias of entry.aliases ?? []) {
        const ak = normalizeLookupKey(alias);
        if (ak && !this.aliasCatalog.has(ak)) {
          this.aliasCatalog.set(ak, entry);
        }
      }
    }
  }

  setTheme(theme: MirrorTheme): void {
    this.theme = theme;
  }

  setInteractionMode(mode: InteractionMode): void {
    this.interactionMode = mode;
    this.canvas.style.pointerEvents = mode === 'interact3d' ? 'auto' : 'none';
    if (this.controls) {
      this.controls.enabled = mode === 'interact3d';
    }
  }

  setOpportunityBoxVisible(visible: boolean): void {
    this.showOpportunityBox = Boolean(visible);
    this.updateOpportunityOverlay();
  }

  resetView(): void {
    if (this.camera) {
      this.camera.position.set(0, 0, 4.6);
      this.camera.lookAt(0, 0, 0);
    }
    if (this.controls) {
      this.controls.target.set(0, 0, 0);
      this.controls.reset();
    }
  }

  isUsingWebGL(): boolean {
    return this.isWebGL;
  }

  getGlbCacheKeys(): string[] {
    return Array.from(this.glbTemplateCache.keys());
  }

  getActiveVisualState(): {
    visualId: string | null;
    concept: string | null;
    color: string | null;
    animation: AnimationInfo | null;
  } {
    return {
      visualId: this.activeVisualId,
      concept: this.activeConcept,
      color: this.activeColor,
      animation: this.activeAnimation,
    };
  }

  /**
   * 60 FPS single-owner sync for VisualOpportunity box & outer anchor group.
   * Updates overlay & anchor group position smoothly WITHOUT clobbering
   * AnimationEngine phase/time or calling controls.update() every frame.
   */
  syncVisualOpportunity(
    opp: BackendVisualOpportunity | null,
    _anchorMode?: SceneAnchorMode
  ): void {
    this.liveOpportunity = opp ? { ...opp } : null;

    if (this.activeAnchorGroup && this.activeVisualId) {
      const [nx, ny] = this.getEffectiveNormalizedCenter();
      const worldPos = this.normalizedToWorld(nx, ny);
      const s = Math.max(0.4, Math.min(2.0, this.activeSpatial?.scale ?? 1.0));
      this.activeAnchorGroup.position.copy(worldPos);
      this.activeAnchorGroup.scale.setScalar(s);
    }

    this.updateOpportunityOverlay();
  }

  applyVisualPlan(plan: VisualPlan): void {
    if (!plan || plan.action === 'NONE') return;

    if (plan.action === 'REMOVE') {
      this.clearActiveVisual();
      return;
    }

    const colorProp = plan.semantic_state?.properties.find((p) => p.startsWith('color:'));
    const nextColor = colorProp ? colorProp.split(':')[1].toLowerCase() : null;

    if (plan.action === 'CREATE') {
      const visualId = plan.visual_id ?? `vis_${Date.now()}`;
      const concept = (plan.concept ?? 'concept').trim();
      this.activeVisualId = visualId;
      this.activeConcept = concept;
      this.activeColor = nextColor;
      this.activeSpatial = plan.spatial ?? null;
      this.activeAnimation = plan.animation ?? null;
      this.activeIsSteelBall = concept.toLowerCase().includes('steel ball');

      this.updateOpportunityOverlay();
      this.loadConceptModel(visualId, concept);
      return;
    }

    // UPDATE / MOVE / ANIMATE preserve existing visual
    if (plan.visual_id) {
      this.activeVisualId = plan.visual_id;
    }
    if (plan.concept && plan.concept !== 'unknown') {
      this.activeConcept = plan.concept;
    }
    if (nextColor) {
      this.activeColor = nextColor;
      if (this.activeObjectWrapper) {
        this.applyColorTint(this.activeObjectWrapper, nextColor);
      }
    }
    if (plan.spatial) {
      this.activeSpatial = plan.spatial;
      this.updateOpportunityOverlay();
      this.applySpatialTransform(true, false);
    }
    if (plan.action === 'ANIMATE' && plan.animation && this.activeVisualId) {
      this.activeAnimation = plan.animation;
      this.applyAnimationConfig(this.activeVisualId, plan.animation);
    } else if (plan.animation && this.activeVisualId) {
      this.activeAnimation = plan.animation;
    }
  }

  clearActiveVisual(): void {
    this.loadSeq += 1;
    if (this.activeVisualId) {
      this.animationEngine.unregister(this.activeVisualId);
    }
    this.clearCurrentObject();
    this.activeVisualId = null;
    this.activeConcept = null;
    this.activeColor = null;
    this.activeSpatial = null;
    this.activeAnimation = null;
    this.activeIsSteelBall = false;
    this.opportunityBoxEl.classList.add('is-hidden');
    this.opportunityBoxEl.setAttribute('aria-hidden', 'true');
    this.opportunityBadgeEl.textContent = '';
    this.opportunityBadgeEl.classList.add('is-hidden');
  }

  private clearCurrentObject(): void {
    this.internalAnimFn = null;
    if (this.activeObjectWrapper) {
      this.activeObjectWrapper.removeFromParent();
      disposeObject3D(this.activeObjectWrapper, !this.activeIsCachedTemplate);
    }
    this.activeObjectWrapper = null;
    this.activeIsCachedTemplate = false;
  }

  private putGlbCache(fileKey: string, template: THREE.Object3D): void {
    const existing = this.glbTemplateCache.get(fileKey);
    if (existing) {
      this.glbTemplateCache.delete(fileKey);
      if (existing !== template) {
        disposeObject3D(existing, true);
      }
    }
    this.glbTemplateCache.set(fileKey, template);

    while (this.glbTemplateCache.size > MAX_GLB_CACHE_SIZE) {
      const oldestKey = this.glbTemplateCache.keys().next().value;
      if (oldestKey === undefined) break;
      const evicted = this.glbTemplateCache.get(oldestKey);
      this.glbTemplateCache.delete(oldestKey);
      if (evicted) {
        disposeObject3D(evicted, true);
      }
    }
  }

  private resolveCatalogEntry(concept: string): CatalogModelEntry | null {
    const rawKey = normalizeLookupKey(concept);
    if (!rawKey) return null;
    const candidates = [rawKey];
    const aliased = SHORT_CONCEPT_ALIASES[rawKey];
    if (aliased) candidates.push(normalizeLookupKey(aliased));

    for (const key of candidates) {
      const direct = this.exactCatalog.get(key) ?? this.aliasCatalog.get(key);
      if (direct) return direct;

      // Fallback check against catalog entries
      for (const entry of this.catalog) {
        const ek = normalizeLookupKey(entry.name);
        if (ek === key) return entry;
        if (entry.aliases.some((a) => normalizeLookupKey(a) === key)) return entry;
      }
    }
    return null;
  }

  private loadConceptModel(visualId: string, concept: string): void {
    const seq = ++this.loadSeq;
    this.clearCurrentObject();

    // If 2D fallback mode without injected GLTF loader, 2D renderer draws directly from activeConcept/activeColor/activeAnimation
    if ((!this.isWebGL && !this.loadGltfFn) || !this.scene) {
      if (this.activeAnimation) {
        this.applyAnimationConfig(visualId, this.activeAnimation);
      }
      return;
    }

    const catalogEntry = this.resolveCatalogEntry(concept);
    if (catalogEntry && (this.gltfLoader || this.loadGltfFn)) {
      const cacheKey = catalogEntry.file;
      const cached = this.glbTemplateCache.get(cacheKey);
      if (cached) {
        this.glbTemplateCache.delete(cacheKey);
        this.glbTemplateCache.set(cacheKey, cached);
        const cloned = cloneTemplateWithOwnedGeometriesAndMaterials(cached);
        this.mountNormalizedModel(visualId, cloned, false, null, true);
        return;
      }

      const url = `./assets/models/${catalogEntry.file}`;
      const loaderPromise = this.loadGltfFn
        ? this.loadGltfFn(url)
        : new Promise<THREE.Object3D>((resolve, reject) => {
            this.gltfLoader!.load(
              url,
              (gltf) => resolve(gltf.scene),
              undefined,
              (err) => reject(err)
            );
          });

      void loaderPromise
        .then((loadedScene) => {
          if (this.disposed) {
            disposeObject3D(loadedScene, true);
            return;
          }
          this.putGlbCache(cacheKey, loadedScene);
          if (seq !== this.loadSeq || visualId !== this.activeVisualId) {
            return;
          }
          const instance = cloneTemplateWithOwnedGeometriesAndMaterials(loadedScene);
          this.mountNormalizedModel(visualId, instance, false, null, true);
        })
        .catch(() => {
          if (this.disposed || seq !== this.loadSeq || visualId !== this.activeVisualId) return;
          const proc = buildProceduralModel(concept);
          this.mountNormalizedModel(
            visualId,
            proc.group,
            proc.isSteelBall,
            proc.updateInternalAnimation ?? null,
            false
          );
        });
      return;
    }

    const proc = buildProceduralModel(concept);
    this.mountNormalizedModel(
      visualId,
      proc.group,
      proc.isSteelBall,
      proc.updateInternalAnimation ?? null,
      false
    );
  }

  private captureBaseMaterials(root: THREE.Object3D): void {
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      if (mesh.userData?.skipColorTint) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const snapshots: MaterialBaseSnapshot[] = mats.map((m) => {
        const std = m as THREE.MeshStandardMaterial;
        return {
          material: m,
          colorHex: std.color ? std.color.getHex() : null,
          vertexColors: Boolean(m.vertexColors),
          emissiveHex: std.emissive ? std.emissive.getHex() : null,
          emissiveIntensity: typeof std.emissiveIntensity === 'number' ? std.emissiveIntensity : 0,
        };
      });
      mesh.userData.baseMaterialSnapshots = snapshots;
      mesh.userData.hasOverrideMaterial = false;
    });
  }

  private mountNormalizedModel(
    visualId: string,
    rawModel: THREE.Object3D,
    isSteelBall: boolean,
    internalAnim: ((t: number) => void) | null,
    isCachedTemplate = false
  ): void {
    if (!this.scene) return;
    this.clearCurrentObject();

    if (isCachedTemplate && this.activeConcept) {
      articulateLoadedModel(this.activeConcept, rawModel);
    }

    // Normalize bounding box to target size (~1.62 world units)
    const box = new THREE.Box3().setFromObject(rawModel);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 0.001);
    const targetSize = 1.62;
    const scale = targetSize / maxDim;

    const pivot = new THREE.Group();
    rawModel.position.sub(center);
    pivot.add(rawModel);
    pivot.scale.setScalar(scale);

    const wrapper = new THREE.Group();
    wrapper.name = `visual:${visualId}`;
    wrapper.add(pivot);

    this.captureBaseMaterials(wrapper);

    this.activeIsSteelBall = this.activeIsSteelBall || isSteelBall;
    this.activeIsCachedTemplate = isCachedTemplate;
    this.internalAnimFn = internalAnim;
    this.activeObjectWrapper = wrapper;

    if (this.activeAnchorGroup) {
      this.activeAnchorGroup.add(wrapper);
    } else {
      this.scene.add(wrapper);
    }

    // Reconcile pending spatial position, color tint, and animation received while loading
    this.applySpatialTransform(true, true);
    if (this.activeColor) {
      this.applyColorTint(wrapper, this.activeColor);
    }
    if (this.activeAnimation) {
      this.applyAnimationConfig(visualId, this.activeAnimation);
    }
  }

  private getAnchorNormalizedPos(): [number, number] {
    const pos = this.activeSpatial?.position;
    if (pos && pos.length >= 2) {
      return [
        Math.max(0.18, Math.min(0.82, pos[0])),
        Math.max(0.22, Math.min(0.78, pos[1])),
      ];
    }
    return [0.5, 0.48];
  }

  private getEffectiveNormalizedCenter(): [number, number] {
    if (this.liveOpportunity?.available) {
      if (this.liveOpportunity.center && this.liveOpportunity.center.length === 2) {
        return [
          Math.max(0.08, Math.min(0.92, this.liveOpportunity.center[0])),
          Math.max(0.10, Math.min(0.90, this.liveOpportunity.center[1])),
        ];
      }
      if (this.liveOpportunity.bbox && this.liveOpportunity.bbox.length === 4) {
        const [x1, y1, x2, y2] = this.liveOpportunity.bbox;
        return [
          Math.max(0.08, Math.min(0.92, (x1 + x2) * 0.5)),
          Math.max(0.10, Math.min(0.90, (y1 + y2) * 0.5)),
        ];
      }
    }
    return this.getAnchorNormalizedPos();
  }

  private normalizedToWorld(nx: number, ny: number): THREE.Vector3 {
    const aspect = this.cssWidth / Math.max(1, this.cssHeight);
    const fovRad = THREE.MathUtils.degToRad(42);
    const dist = 4.6;
    const halfH = Math.tan(fovRad / 2) * dist;
    const halfW = halfH * aspect;
    const clampedNx = Math.max(0.05, Math.min(0.95, nx));
    const clampedNy = Math.max(0.05, Math.min(0.95, ny));
    const wx = (clampedNx - 0.5) * 2 * halfW;
    const wy = (0.5 - clampedNy) * 2 * halfH;
    return new THREE.Vector3(wx, wy, 0);
  }

  private applySpatialTransform(_updateControlsTarget = true, registerPose = false): void {
    const [nx, ny] = this.getEffectiveNormalizedCenter();
    const worldPos = this.normalizedToWorld(nx, ny);
    const s = Math.max(0.4, Math.min(2.0, this.activeSpatial?.scale ?? 1.0));

    if (this.activeAnchorGroup && this.activeObjectWrapper && this.activeVisualId) {
      this.activeAnchorGroup.position.copy(worldPos);
      this.activeAnchorGroup.scale.setScalar(s);
      if (registerPose) {
        this.activeObjectWrapper.position.set(0, 0, 0);
        this.activeObjectWrapper.rotation.set(0, 0, 0);
        this.activeObjectWrapper.scale.setScalar(1);
        this.animationEngine.registerBasePose(this.activeVisualId, this.activeObjectWrapper);
      }
    } else if (this.activeObjectWrapper && this.activeVisualId) {
      if (registerPose) {
        this.activeObjectWrapper.position.copy(worldPos);
        this.activeObjectWrapper.scale.setScalar(s);
        this.animationEngine.registerBasePose(this.activeVisualId, this.activeObjectWrapper);
      } else {
        this.animationEngine.updateBaseSpatial(
          this.activeVisualId,
          worldPos,
          new THREE.Vector3(s, s, s)
        );
      }
    }
  }

  applyColorTint(root: THREE.Object3D, colorName: string): void {
    const hex = COLOR_HEX_MAP[colorName.toLowerCase()];
    if (hex === undefined) return;
    const targetColor = new THREE.Color(hex);

    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      if (mesh.userData?.skipColorTint) return;

      const wasArray = Array.isArray(mesh.material);
      const currentMats = wasArray
        ? (mesh.material as THREE.Material[])
        : [mesh.material as THREE.Material];

      let snapshots = mesh.userData?.baseMaterialSnapshots as
        | MaterialBaseSnapshot[]
        | undefined;
      if (!Array.isArray(snapshots) || snapshots.length !== currentMats.length) {
        snapshots = currentMats.map((m) => {
          const std = m as THREE.MeshStandardMaterial;
          return {
            material: m,
            colorHex: std.color ? std.color.getHex() : null,
            vertexColors: Boolean(m.vertexColors),
            emissiveHex: std.emissive ? std.emissive.getHex() : null,
            emissiveIntensity: typeof std.emissiveIntensity === 'number' ? std.emissiveIntensity : 0,
          };
        });
        mesh.userData.baseMaterialSnapshots = snapshots;
      }

      if (mesh.userData.hasOverrideMaterial) {
        for (const oldOverride of currentMats) {
          if (!snapshots.some((s) => s.material === oldOverride)) {
            oldOverride.dispose();
          }
        }
      }

      const nextMats = snapshots.map((snap) => {
        const copy = snap.material.clone();
        const std = copy as THREE.MeshStandardMaterial;
        if (std.color) {
          if (snap.colorHex !== null) {
            std.color.setHex(snap.colorHex);
          }
          std.color.lerp(targetColor, 0.85);
        }
        if (std.emissive && snap.emissiveHex !== null) {
          std.emissive.setHex(snap.emissiveHex);
        }
        if (typeof std.emissiveIntensity === 'number') {
          std.emissiveIntensity = snap.emissiveIntensity;
        }
        if (copy.vertexColors) {
          copy.vertexColors = false;
        }
        copy.needsUpdate = true;
        return copy;
      });

      mesh.userData.hasOverrideMaterial = true;
      mesh.material = wasArray ? nextMats : nextMats[0];
    });
  }

  private applyAnimationConfig(visualId: string, anim: AnimationInfo): void {
    const normType = normalizeAnimType(anim.type ?? anim.state);
    if (normType === 'pause') {
      this.animationEngine.pause(visualId);
      return;
    }
    if (normType === 'resume') {
      this.animationEngine.resume(visualId);
      return;
    }
    if (normType === 'stop') {
      this.animationEngine.stop(visualId, this.activeObjectWrapper);
      return;
    }
    this.animationEngine.start(visualId, anim, {
      accelerate: this.activeIsSteelBall && normType === 'spin',
    });
  }

  private getOpportunityBoxRect(): { x: number; y: number; w: number; h: number } {
    if (this.liveOpportunity?.available && this.liveOpportunity.bbox?.length === 4) {
      const [x1, y1, x2, y2] = this.liveOpportunity.bbox;
      const rawW = Math.round((x2 - x1) * this.cssWidth);
      const rawH = Math.round((y2 - y1) * this.cssHeight);
      const boxW = Math.round(Math.min(this.cssWidth - 20, Math.max(120, rawW)));
      const boxH = Math.round(Math.min(this.cssHeight - 40, Math.max(110, rawH)));
      const cx = ((x1 + x2) * 0.5) * this.cssWidth;
      const cy = ((y1 + y2) * 0.5) * this.cssHeight;
      const x = Math.round(Math.max(10, Math.min(this.cssWidth - boxW - 10, cx - boxW / 2)));
      const y = Math.round(Math.max(30, Math.min(this.cssHeight - boxH - 10, cy - boxH / 2)));
      return { x, y, w: boxW, h: boxH };
    }

    const [nx, ny] = this.getEffectiveNormalizedCenter();
    const boxW = Math.round(Math.min(250, Math.max(138, this.cssWidth * 0.34)));
    const boxH = Math.round(Math.min(220, Math.max(122, this.cssHeight * 0.44)));
    const x = Math.round(Math.max(10, Math.min(this.cssWidth - boxW - 10, nx * this.cssWidth - boxW / 2)));
    const y = Math.round(Math.max(30, Math.min(this.cssHeight - boxH - 10, ny * this.cssHeight - boxH / 2)));
    return { x, y, w: boxW, h: boxH };
  }

  private updateOpportunityOverlay(): void {
    if (!this.activeConcept) {
      this.opportunityBoxEl.classList.add('is-hidden');
      this.opportunityBoxEl.setAttribute('aria-hidden', 'true');
      this.opportunityBadgeEl.textContent = '';
      this.opportunityBadgeEl.classList.add('is-hidden');
      return;
    }

    const { x, y, w, h } = this.getOpportunityBoxRect();
    this.opportunityBoxEl.style.left = `${x}px`;
    this.opportunityBoxEl.style.top = `${y}px`;
    this.opportunityBoxEl.style.width = `${w}px`;
    this.opportunityBoxEl.style.height = `${h}px`;
    this.opportunityBoxEl.classList.toggle('is-hidden', !this.showOpportunityBox);
    this.opportunityBoxEl.setAttribute('aria-hidden', String(!this.showOpportunityBox));

    this.opportunityBadgeEl.textContent = formatConceptBadgeText(this.activeConcept);
    this.opportunityBadgeEl.classList.remove('is-hidden');
  }

  resize(): void {
    const rect =
      typeof this.container.getBoundingClientRect === 'function'
        ? this.container.getBoundingClientRect()
        : { width: 640, height: 400 };
    const w = Math.max(240, Math.round(rect.width || 640));
    const h = Math.max(180, Math.round(rect.height || 400));
    const dpr =
      typeof window !== 'undefined' && typeof window.devicePixelRatio === 'number'
        ? Math.min(2, window.devicePixelRatio || 1)
        : 1;

    this.cssWidth = w;
    this.cssHeight = h;

    if (this.isWebGL && this.renderer && this.camera) {
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.applySpatialTransform(false, false);
    } else if (this.fallbackCtx) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.fallbackCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    this.updateOpportunityOverlay();
  }

  drawCompositeTo(targetCtx: CanvasRenderingContext2D, width: number, height: number): void {
    if (this.isWebGL && this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
    targetCtx.drawImage(this.canvas, 0, 0, width, height);

    // Draw dashed Visual Opportunity box + badge onto snapshot composite only when enabled
    if (this.activeConcept && this.showOpportunityBox) {
      const { x, y, w, h } = this.getOpportunityBoxRect();
      const sx = (x / Math.max(1, this.cssWidth)) * width;
      const sy = (y / Math.max(1, this.cssHeight)) * height;
      const sw = (w / Math.max(1, this.cssWidth)) * width;
      const sh = (h / Math.max(1, this.cssHeight)) * height;

      targetCtx.save();
      targetCtx.setLineDash([10, 6]);
      targetCtx.strokeStyle = this.theme === 'chalkboard' ? '#fde047' : '#f59e0b';
      targetCtx.lineWidth = 2.5;
      targetCtx.strokeRect(sx, sy, sw, sh);

      const label = formatConceptBadgeText(this.activeConcept);
      targetCtx.font = '600 13px "Patrick Hand", sans-serif';
      const tw = targetCtx.measureText(label).width;
      const bx = sx + 4;
      const by = Math.max(4, sy - 24);
      targetCtx.fillStyle = '#1e1b2e';
      targetCtx.fillRect(bx, by, tw + 14, 22);
      targetCtx.strokeStyle = '#f59e0b';
      targetCtx.setLineDash([]);
      targetCtx.lineWidth = 1.5;
      targetCtx.strokeRect(bx, by, tw + 14, 22);
      targetCtx.fillStyle = '#fde047';
      targetCtx.fillText(label, bx + 7, by + 15);
      targetCtx.restore();
    }
  }

  private startLoop(): void {
    if (typeof requestAnimationFrame !== 'function') {
      return;
    }
    const tick = () => {
      if (this.disposed) return;
      const nowSec = (nowPerfMs() - this.startPerfMs) / 1000;
      if (this.isWebGL && this.renderer && this.scene && this.camera) {
        if (this.activeObjectWrapper && this.activeVisualId) {
          const track = this.animationEngine.getTrack(this.activeVisualId);
          const animT = this.animationEngine.apply(this.activeVisualId, this.activeObjectWrapper, nowSec);
          if (this.internalAnimFn && (!track || track.state === 'running')) {
            this.internalAnimFn(track ? animT : nowSec);
          }
        }
        if (this.isUserOrbiting) {
          this.controls?.update();
        }
        this.renderer.render(this.scene, this.camera);
      } else if (this.fallbackCtx) {
        this.render2DFallback(nowSec);
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private render2DFallback(nowSec: number): void {
    const ctx = this.fallbackCtx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.cssWidth, this.cssHeight);
    if (!this.activeConcept) return;

    const { x, y, w, h } = this.getOpportunityBoxRect();
    const cx = x + w / 2;
    const cy = y + h / 2;
    const baseColor =
      (this.activeColor && COLOR_CSS_MAP[this.activeColor]) ||
      (this.activeIsSteelBall ? '#22c55e' : this.theme === 'chalkboard' ? '#38bdf8' : '#2563eb');
    const ink = this.theme === 'chalkboard' ? '#f8f5eb' : '#1e1b2e';

    // Compute animation transform for 2D isometric fallback
    const track = this.activeVisualId ? this.animationEngine.getTrack(this.activeVisualId) : null;
    let t = nowSec;
    let animType = 'rotate';
    let speed = 1;
    if (track) {
      if (track.state === 'stopped') {
        t = 0;
        animType = 'stop';
      } else if (track.state === 'paused') {
        t = track.pausedT ?? track.lastT;
        animType = normalizeAnimType(track.config.type);
        speed = track.config.speed || 1;
      } else {
        t = Math.max(0, nowSec - track.startTimeSec);
        track.lastT = t;
        animType = normalizeAnimType(track.config.type);
        speed = track.config.speed || 1;
      }
    }

    let dx = 0;
    let dy = 0;
    let rot = t * 0.7;
    let scl = 1;
    let isGlowing = false;
    let isOperating = false;
    let isPlaying = false;
    let isStopped = false;
    if (animType === 'spin') rot = t * speed * (this.activeIsSteelBall ? 4.5 : 2.6);
    else if (animType === 'rotate') rot = t * speed * 1.5;
    else if (animType === 'operate') {
      rot = 0;
      isOperating = true;
    } else if (animType === 'bounce') dy = -Math.abs(Math.sin(t * speed * 2.5)) * 22;
    else if (animType === 'hover' || animType === 'oscillate') dy = Math.sin(t * speed * 2.4) * 14;
    else if (animType === 'float') {
      dy = -(6 + 6 * Math.sin(t * speed * 1.8));
      rot = Math.sin(t * speed * 1.2) * 0.04;
    } else if (animType === 'jump') {
      const hop = Math.abs(Math.sin(t * speed * 3.2));
      dy = -hop * 26;
      scl = 1 + 0.05 * (hop - 0.3);
    } else if (animType === 'wobble') {
      rot = Math.sin(t * speed * 4.5) * 0.22;
    } else if (animType === 'breathe') {
      scl = 1 + 0.06 * (0.5 - 0.5 * Math.cos(t * speed * 1.6));
    } else if (animType === 'glow') {
      rot = 0;
      isGlowing = true;
    } else if (animType === 'play') {
      dy = -Math.abs(Math.sin(t * speed * 3.4)) * 12;
      rot = Math.sin(t * speed * 2.2) * 0.14;
      isPlaying = true;
    } else if (animType === 'pulse' || animType === 'scale') {
      scl = 1 + 0.2 * Math.sin(t * speed * 2.5);
    } else if (animType === 'swing') rot = Math.sin(t * speed * 2.4) * 0.45;
    else if (animType === 'shake') {
      dx = Math.sin(t * speed * 11.3) * 8;
      dy = Math.sin(t * speed * 14.7) * 4;
    } else if (animType === 'orbit') {
      dx = Math.cos(t * speed * 1.8) * 26;
      dy = Math.sin(t * speed * 1.8) * 12;
    } else if (animType === 'stop') {
      rot = 0;
      isStopped = true;
    }

    const userScale = Math.max(0.4, Math.min(2.0, this.activeSpatial?.scale ?? 1.0));
    const r = Math.min(w, h) * 0.27 * userScale * scl;
    const conceptLower = this.activeConcept.toLowerCase();
    const rotorAngle = isOperating ? t * speed * 5.0 : 0;

    ctx.save();
    ctx.translate(cx + dx, cy + dy);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    if (isGlowing) {
      ctx.save();
      ctx.fillStyle = 'rgba(251, 191, 36, 0.24)';
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.18, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    if (
      /\b(?:electric\s+bulb|light\s+bulb|incandescent\s+bulb|lamp\s+bulb|lightbulb|bulb)\b/i.test(
        conceptLower
      )
    ) {
      ctx.rotate(rot * 0.15);
      // Glass dome
      ctx.fillStyle = isGlowing
        ? 'rgba(254, 240, 138, 0.78)'
        : this.activeColor
          ? baseColor
          : 'rgba(219, 244, 255, 0.55)';
      ctx.beginPath();
      ctx.arc(0, -r * 0.22, r * 0.54, Math.PI * 0.82, Math.PI * 0.18, false);
      ctx.lineTo(r * 0.24, r * 0.34);
      ctx.lineTo(-r * 0.24, r * 0.34);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Filament & support wires
      ctx.save();
      ctx.strokeStyle = isGlowing ? '#f59e0b' : '#b45309';
      ctx.lineWidth = isGlowing ? 3.2 : 2;
      ctx.beginPath();
      ctx.moveTo(-r * 0.12, r * 0.3);
      ctx.lineTo(-r * 0.18, -r * 0.15);
      ctx.lineTo(-r * 0.06, -r * 0.28);
      ctx.lineTo(0, -r * 0.16);
      ctx.lineTo(r * 0.06, -r * 0.28);
      ctx.lineTo(r * 0.18, -r * 0.15);
      ctx.lineTo(r * 0.12, r * 0.3);
      ctx.stroke();
      ctx.restore();

      // Brass collar + ribbed Edison screw base
      ctx.fillStyle = '#d4a84f';
      ctx.fillRect(-r * 0.26, r * 0.34, r * 0.52, r * 0.12);
      ctx.strokeRect(-r * 0.26, r * 0.34, r * 0.52, r * 0.12);

      ctx.fillStyle = '#cbd5e1';
      ctx.fillRect(-r * 0.22, r * 0.46, r * 0.44, r * 0.28);
      ctx.strokeRect(-r * 0.22, r * 0.46, r * 0.44, r * 0.28);
    } else if (/\bapple\b/i.test(conceptLower)) {
      ctx.rotate(rot * 0.2);
      // Apple body
      ctx.fillStyle = this.activeColor ? baseColor : '#ef4444';
      ctx.beginPath();
      ctx.ellipse(-r * 0.2, 0, r * 0.45, r * 0.54, -0.1, 0, Math.PI * 2);
      ctx.ellipse(r * 0.2, 0, r * 0.45, r * 0.54, 0.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Curved brown stem
      ctx.save();
      ctx.strokeStyle = '#6b4423';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(0, -r * 0.44);
      ctx.quadraticCurveTo(r * 0.04, -r * 0.68, r * 0.14, -r * 0.78);
      ctx.stroke();
      ctx.restore();

      // Green leaf
      ctx.fillStyle = '#22c55e';
      ctx.beginPath();
      ctx.ellipse(r * 0.26, -r * 0.62, r * 0.22, r * 0.09, -0.45, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (/\b(?:electric\s+motor|motor|induction\s+motor|ac\s+motor)\b/i.test(conceptLower)) {
      ctx.rotate(rot * 0.2);
      // Stationary stator housing + fins + mounting feet
      ctx.fillStyle = this.activeColor ? baseColor : '#2563eb';
      ctx.fillRect(-r * 0.62, -r * 0.36, r * 0.92, r * 0.72);
      ctx.strokeRect(-r * 0.62, -r * 0.36, r * 0.92, r * 0.72);
      for (let fy = -0.22; fy <= 0.22; fy += 0.14) {
        ctx.beginPath();
        ctx.moveTo(-r * 0.58, r * fy);
        ctx.lineTo(r * 0.26, r * fy);
        ctx.stroke();
      }
      // Top junction box + indicator LED
      ctx.fillStyle = '#334155';
      ctx.fillRect(-r * 0.28, -r * 0.56, r * 0.34, r * 0.2);
      ctx.strokeRect(-r * 0.28, -r * 0.56, r * 0.34, r * 0.2);
      ctx.fillStyle = isOperating ? '#22c55e' : '#166534';
      ctx.beginPath();
      ctx.arc(-r * 0.11, -r * 0.46, 4.5, 0, Math.PI * 2);
      ctx.fill();
      // Rotating shaft + pulley fan on right
      ctx.fillStyle = '#cbd5e1';
      ctx.fillRect(r * 0.3, -r * 0.08, r * 0.34, r * 0.16);
      ctx.strokeRect(r * 0.3, -r * 0.08, r * 0.34, r * 0.16);
      ctx.save();
      ctx.translate(r * 0.68, 0);
      ctx.rotate(rotorAngle);
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 4;
      for (let i = 0; i < 4; i += 1) {
        const a = (i * Math.PI) / 2;
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(Math.cos(a) * r * 0.28, Math.sin(a) * r * 0.28);
        ctx.stroke();
      }
      ctx.restore();
    } else if (/\b(?:wind\s+turbine|windmill|wind\s+mill)\b/i.test(conceptLower)) {
      ctx.rotate(rot * 0.15);
      // Stationary tower + nacelle
      ctx.fillStyle = this.activeColor ? baseColor : '#e2e8f0';
      ctx.beginPath();
      ctx.moveTo(-r * 0.1, r * 0.85);
      ctx.lineTo(r * 0.1, r * 0.85);
      ctx.lineTo(r * 0.05, -r * 0.22);
      ctx.lineTo(-r * 0.05, -r * 0.22);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.fillRect(-r * 0.18, -r * 0.34, r * 0.36, r * 0.16);
      ctx.strokeRect(-r * 0.18, -r * 0.34, r * 0.36, r * 0.16);

      // Rotating 3-blade rotor
      ctx.save();
      ctx.translate(0, -r * 0.26);
      ctx.rotate(rotorAngle);
      for (let i = 0; i < 3; i += 1) {
        ctx.save();
        ctx.rotate((i * Math.PI * 2) / 3);
        ctx.fillStyle = this.activeColor ? baseColor : '#f8fafc';
        ctx.beginPath();
        ctx.ellipse(0, -r * 0.34, r * 0.07, r * 0.34, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
      ctx.fillStyle = '#475569';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    } else if (/\b(?:ceiling\s+fan|desk\s+fan|table\s+fan|electric\s+fan|cooling\s+fan|fan)\b/i.test(conceptLower)) {
      ctx.rotate(rot * 0.15);
      // Stationary base + neck + guard cage
      ctx.fillStyle = this.activeColor ? baseColor : '#64748b';
      ctx.fillRect(-r * 0.34, r * 0.64, r * 0.68, r * 0.14);
      ctx.strokeRect(-r * 0.34, r * 0.64, r * 0.68, r * 0.14);
      ctx.fillRect(-r * 0.07, r * 0.24, r * 0.14, r * 0.4);
      ctx.strokeRect(-r * 0.07, r * 0.24, r * 0.14, r * 0.4);

      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(0, -r * 0.18, r * 0.56, 0, Math.PI * 2);
      ctx.stroke();

      // Rotating fan blades
      ctx.save();
      ctx.translate(0, -r * 0.18);
      ctx.rotate(rotorAngle);
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2;
      ctx.fillStyle = '#38bdf8';
      for (let i = 0; i < 4; i += 1) {
        ctx.save();
        ctx.rotate((i * Math.PI) / 2);
        ctx.beginPath();
        ctx.ellipse(0, -r * 0.26, r * 0.1, r * 0.22, 0.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
      ctx.fillStyle = '#334155';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    } else if (/\b(?:desk\s+lamp|table\s+lamp|reading\s+lamp|study\s+light|lamp)\b/i.test(conceptLower)) {
      ctx.rotate(rot * 0.15);
      // Base + articulated stem
      ctx.fillStyle = this.activeColor ? baseColor : '#334155';
      ctx.fillRect(-r * 0.36, r * 0.62, r * 0.72, r * 0.14);
      ctx.strokeRect(-r * 0.36, r * 0.62, r * 0.72, r * 0.14);
      ctx.save();
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.moveTo(-r * 0.08, r * 0.62);
      ctx.lineTo(-r * 0.22, 0);
      ctx.lineTo(r * 0.18, -r * 0.36);
      ctx.stroke();
      ctx.restore();

      if (isGlowing) {
        ctx.fillStyle = 'rgba(254, 240, 138, 0.42)';
        ctx.beginPath();
        ctx.moveTo(r * 0.04, -r * 0.14);
        ctx.lineTo(-r * 0.22, r * 0.48);
        ctx.lineTo(r * 0.56, r * 0.48);
        ctx.lineTo(r * 0.32, -r * 0.14);
        ctx.closePath();
        ctx.fill();
      }

      // Shade + inner bulb
      ctx.fillStyle = isGlowing ? '#fbbf24' : '#fef3c7';
      ctx.beginPath();
      ctx.arc(r * 0.18, -r * 0.14, r * 0.12, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = this.activeColor ? baseColor : '#2563eb';
      ctx.beginPath();
      ctx.moveTo(0, -r * 0.44);
      ctx.lineTo(r * 0.36, -r * 0.44);
      ctx.lineTo(r * 0.44, -r * 0.14);
      ctx.lineTo(-r * 0.08, -r * 0.14);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (/\b(?:candle|wax\s+candle|birthday\s+candle)\b/i.test(conceptLower)) {
      ctx.rotate(rot * 0.15);
      // Candle holder + wax body
      ctx.fillStyle = '#d4a84f';
      ctx.fillRect(-r * 0.38, r * 0.62, r * 0.76, r * 0.14);
      ctx.strokeRect(-r * 0.38, r * 0.62, r * 0.76, r * 0.14);

      ctx.fillStyle = this.activeColor ? baseColor : '#fef3c7';
      ctx.fillRect(-r * 0.26, -r * 0.26, r * 0.52, r * 0.88);
      ctx.strokeRect(-r * 0.26, -r * 0.26, r * 0.52, r * 0.88);

      // Wick
      ctx.strokeStyle = '#1e293b';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(0, -r * 0.26);
      ctx.lineTo(0, -r * 0.4);
      ctx.stroke();

      // Flame hidden when stopped
      if (!isStopped) {
        const flick = Math.sin(t * speed * 11) * 0.08;
        ctx.save();
        ctx.translate(0, -r * 0.42);
        ctx.rotate(flick);
        ctx.fillStyle = '#f97316';
        ctx.beginPath();
        ctx.ellipse(0, -r * 0.16, r * 0.12, r * 0.22, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#fef08a';
        ctx.beginPath();
        ctx.ellipse(0, -r * 0.12, r * 0.06, r * 0.12, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    } else if (/\b(?:cat|kitty|kitten)\b/i.test(conceptLower)) {
      ctx.rotate(rot * 0.35);
      const tailWag = isPlaying ? Math.sin(t * speed * 7.5) * 0.35 : Math.sin(t * 2) * 0.1;
      // Curved tail
      ctx.save();
      ctx.translate(-r * 0.45, r * 0.12);
      ctx.rotate(tailWag);
      ctx.strokeStyle = this.activeColor ? baseColor : '#d97706';
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.quadraticCurveTo(-r * 0.45, -r * 0.25, -r * 0.25, -r * 0.58);
      ctx.stroke();
      ctx.restore();

      // Body
      ctx.fillStyle = this.activeColor ? baseColor : '#d97706';
      ctx.beginPath();
      ctx.ellipse(-r * 0.08, r * 0.16, r * 0.48, r * 0.3, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Head + pointed ears
      ctx.save();
      ctx.translate(r * 0.36, -r * 0.16);
      if (isPlaying) {
        ctx.rotate(Math.sin(t * speed * 2.6) * 0.14);
      }
      ctx.fillStyle = this.activeColor ? baseColor : '#d97706';
      ctx.beginPath();
      ctx.moveTo(-r * 0.22, -r * 0.18);
      ctx.lineTo(-r * 0.26, -r * 0.48);
      ctx.lineTo(-r * 0.04, -r * 0.26);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(r * 0.22, -r * 0.18);
      ctx.lineTo(r * 0.26, -r * 0.48);
      ctx.lineTo(r * 0.04, -r * 0.26);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(0, 0, r * 0.28, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Eyes & nose
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.arc(-r * 0.09, -r * 0.04, 3, 0, Math.PI * 2);
      ctx.arc(r * 0.09, -r * 0.04, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#f43f5e';
      ctx.beginPath();
      ctx.arc(0, r * 0.05, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    } else if (conceptLower.includes('atom')) {
      ctx.fillStyle = '#ef4444';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.24, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      for (let i = 0; i < 3; i += 1) {
        ctx.save();
        ctx.rotate((i * Math.PI) / 3 + rot * 0.25);
        ctx.strokeStyle = baseColor;
        ctx.beginPath();
        ctx.ellipse(0, 0, r, r * 0.36, 0, 0, Math.PI * 2);
        ctx.stroke();
        const ex = r * Math.cos(t * 2.6 + i * 2);
        const ey = r * 0.36 * Math.sin(t * 2.6 + i * 2);
        ctx.fillStyle = '#fde047';
        ctx.beginPath();
        ctx.arc(ex, ey, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    } else if (conceptLower.includes('water') || conceptLower.includes('h2o') || conceptLower.includes('molecule')) {
      ctx.rotate(Math.sin(rot * 0.6) * 0.35);
      ctx.strokeStyle = ink;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(0, -r * 0.2);
      ctx.lineTo(-r * 0.68, r * 0.45);
      ctx.moveTo(0, -r * 0.2);
      ctx.lineTo(r * 0.68, r * 0.45);
      ctx.stroke();

      ctx.lineWidth = 2;
      ctx.fillStyle = this.activeColor ? baseColor : '#ef4444';
      ctx.beginPath();
      ctx.arc(0, -r * 0.2, r * 0.36, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      for (const hx of [-r * 0.68, r * 0.68]) {
        ctx.beginPath();
        ctx.arc(hx, r * 0.45, r * 0.22, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    } else if (conceptLower.includes('saturn') || conceptLower.includes('solar')) {
      ctx.fillStyle = this.activeColor ? baseColor : '#f59e0b';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.52, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.save();
      ctx.rotate(-0.35 + Math.sin(rot * 0.5) * 0.15);
      ctx.strokeStyle = '#fde68a';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 1.15, r * 0.32, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else if (this.activeIsSteelBall) {
      ctx.fillStyle = this.activeColor ? baseColor : '#22c55e';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.72, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.save();
      ctx.rotate(rot);
      ctx.strokeStyle = '#14532d';
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 0.72, r * 0.24, 0, 0, Math.PI * 2);
      ctx.ellipse(0, 0, r * 0.24, r * 0.72, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else {
      // Isometric wireframe + shaded polyhedron sketch
      ctx.rotate(rot * 0.6);
      const pts: Array<[number, number]> = [];
      for (let i = 0; i < 6; i += 1) {
        const a = (i / 6) * Math.PI * 2;
        pts.push([Math.cos(a) * r * 0.78, Math.sin(a) * r * 0.78]);
      }
      ctx.fillStyle = baseColor;
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.stroke();

      // Inner isometric facets
      ctx.beginPath();
      for (let i = 0; i < 6; i += 2) {
        ctx.moveTo(0, 0);
        ctx.lineTo(pts[i][0], pts[i][1]);
      }
      ctx.stroke();
    }

    ctx.restore();
  }

  destroy(): void {
    this.disposed = true;
    this.loadSeq += 1;
    if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.clearCurrentObject();
    for (const template of this.glbTemplateCache.values()) {
      disposeObject3D(template, true);
    }
    this.glbTemplateCache.clear();
    if (this.activeAnchorGroup) {
      this.activeAnchorGroup.removeFromParent();
      this.activeAnchorGroup = null;
    }
    this.controls?.dispose();
    this.controls = null;
    this.renderer?.dispose();
    this.renderer = null;
    this.canvas.remove?.();
    this.opportunityBoxEl.remove?.();
    this.opportunityBadgeEl.remove?.();
  }
}
