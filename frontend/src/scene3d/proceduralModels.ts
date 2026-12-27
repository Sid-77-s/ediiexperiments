import * as THREE from 'three';

export interface ProceduralBuildResult {
  group: THREE.Group;
  isSteelBall: boolean;
  updateInternalAnimation?: (t: number) => void;
}

const PROCEDURAL_KEYWORDS = [
  'apple',
  'red apple',
  'green apple',
  'electric bulb',
  'light bulb',
  'incandescent bulb',
  'lamp bulb',
  'lightbulb',
  'bulb',
  'electric motor',
  'motor',
  'induction motor',
  'ac motor',
  'electromotor',
  'drive motor',
  'wind turbine',
  'wind_turbine',
  'wind generator',
  'wind mill',
  'windmill',
  'renewable energy turbine',
  'fan',
  'desk fan',
  'table fan',
  'electric fan',
  'cooling fan',
  'ceiling fan',
  'desk lamp',
  'table lamp',
  'reading lamp',
  'study light',
  'task light',
  'lamp',
  'candle',
  'wax candle',
  'birthday candle',
  'cat',
  'kitty',
  'kitten',
  'water molecule',
  'h2o',
  'co2',
  'carbon dioxide',
  'methane',
  'ch4',
  'oxygen atom',
  'hydrogen atom',
  'atom',
  'solar system',
  'wave',
  'human heart',
  'heart',
  'gear train',
  'planetary gear',
  'electrical circuit',
  'circuit',
  'steel ball',
];

function matchesWordPhrase(lower: string, keyword: string): boolean {
  const escaped = keyword.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`(?:^|[^a-z0-9])${escaped}(?:$|[^a-z0-9])`, 'i');
  return re.test(lower);
}

export function isProceduralConcept(concept: string): boolean {
  const lower = concept.trim().toLowerCase();
  if (!lower) return false;
  return PROCEDURAL_KEYWORDS.some((kw) => lower === kw || matchesWordPhrase(lower, kw));
}

function makeMat(
  color: number,
  opts: {
    metalness?: number;
    roughness?: number;
    emissive?: number;
    emissiveIntensity?: number;
    side?: THREE.Side;
    transparent?: boolean;
    opacity?: number;
    depthWrite?: boolean;
  } = {}
): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color,
    metalness: opts.metalness ?? 0.25,
    roughness: opts.roughness ?? 0.45,
    emissive: opts.emissive ?? 0x000000,
    emissiveIntensity: opts.emissiveIntensity ?? 0,
    side: opts.side ?? THREE.FrontSide,
    transparent: opts.transparent ?? false,
    opacity: opts.opacity ?? 1,
    depthWrite: opts.depthWrite ?? true,
  });
}

function buildAtom(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const nucleus = new THREE.Group();
  const protonMat = makeMat(0xef4444, { roughness: 0.35 });
  const neutronMat = makeMat(0x22c55e, { roughness: 0.35 });
  const nucleonGeo = new THREE.SphereGeometry(0.14, 16, 12);
  const offsets: Array<[number, number, number, boolean]> = [
    [0, 0, 0, true],
    [0.14, 0.09, -0.05, false],
    [-0.12, 0.11, 0.08, true],
    [0.08, -0.14, 0.1, false],
    [-0.1, -0.1, -0.11, true],
    [0.11, -0.04, -0.14, false],
  ];
  for (const [x, y, z, isProton] of offsets) {
    const m = new THREE.Mesh(nucleonGeo, isProton ? protonMat : neutronMat);
    m.position.set(x, y, z);
    nucleus.add(m);
  }
  group.add(nucleus);

  const ringMat = makeMat(0x38bdf8, { metalness: 0.4, roughness: 0.3, emissive: 0x0284c7, emissiveIntensity: 0.2 });
  const electronMat = makeMat(0xfde047, { emissive: 0xfacc15, emissiveIntensity: 0.5, roughness: 0.2 });
  const ringGeo = new THREE.TorusGeometry(0.95, 0.02, 10, 48);
  const eGeo = new THREE.SphereGeometry(0.08, 14, 10);

  const orbitalAngles: Array<[number, number, number]> = [
    [0, 0, 0],
    [Math.PI / 3, Math.PI / 6, 0],
    [-Math.PI / 3, Math.PI / 4, 0],
  ];
  const electrons: THREE.Mesh[] = [];

  for (const [rx, ry, rz] of orbitalAngles) {
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.set(rx, ry, rz);
    const electron = new THREE.Mesh(eGeo, electronMat);
    electron.position.set(0.95, 0, 0);
    ring.add(electron);
    electrons.push(electron);
    group.add(ring);
  }

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const speeds = [2.4, 3.1, 2.7];
      electrons.forEach((e, idx) => {
        const ang = t * speeds[idx] + idx * 1.6;
        e.position.set(0.95 * Math.cos(ang), 0.95 * Math.sin(ang), 0);
      });
      nucleus.rotation.y = t * 0.6;
    },
  };
}

function buildMolecule(concept: string): ProceduralBuildResult {
  const lower = concept.toLowerCase();
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  type AtomSpec = { sym: string; pos: [number, number, number]; r: number; color: number };
  let atoms: AtomSpec[] = [];
  let bonds: Array<[number, number]> = [];

  if (lower.includes('water') || lower.includes('h2o')) {
    const halfAngle = THREE.MathUtils.degToRad(104.5 * 0.5);
    const d = 0.78;
    atoms = [
      { sym: 'O', pos: [0, 0.22, 0], r: 0.34, color: 0xef4444 },
      { sym: 'H', pos: [-d * Math.sin(halfAngle), 0.22 - d * Math.cos(halfAngle), 0], r: 0.21, color: 0xf8fafc },
      { sym: 'H', pos: [d * Math.sin(halfAngle), 0.22 - d * Math.cos(halfAngle), 0], r: 0.21, color: 0xf8fafc },
    ];
    bonds = [[0, 1], [0, 2]];
  } else if (lower.includes('co2') || lower.includes('carbon dioxide')) {
    atoms = [
      { sym: 'C', pos: [0, 0, 0], r: 0.32, color: 0x334155 },
      { sym: 'O', pos: [-0.88, 0, 0], r: 0.30, color: 0xef4444 },
      { sym: 'O', pos: [0.88, 0, 0], r: 0.30, color: 0xef4444 },
    ];
    bonds = [[0, 1], [0, 2]];
  } else if (lower.includes('methane') || lower.includes('ch4')) {
    const s = 0.54;
    atoms = [
      { sym: 'C', pos: [0, 0, 0], r: 0.33, color: 0x334155 },
      { sym: 'H', pos: [s, s, s], r: 0.20, color: 0xf8fafc },
      { sym: 'H', pos: [-s, -s, s], r: 0.20, color: 0xf8fafc },
      { sym: 'H', pos: [-s, s, -s], r: 0.20, color: 0xf8fafc },
      { sym: 'H', pos: [s, -s, -s], r: 0.20, color: 0xf8fafc },
    ];
    bonds = [[0, 1], [0, 2], [0, 3], [0, 4]];
  } else {
    atoms = [
      { sym: 'C', pos: [-0.45, 0, 0], r: 0.30, color: 0x334155 },
      { sym: 'C', pos: [0.35, 0, 0], r: 0.30, color: 0x334155 },
      { sym: 'O', pos: [0.82, 0.45, 0], r: 0.28, color: 0xef4444 },
      { sym: 'H', pos: [1.22, 0.18, 0], r: 0.18, color: 0xf8fafc },
    ];
    bonds = [[0, 1], [1, 2], [2, 3]];
  }

  for (const a of atoms) {
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(a.r, 24, 18),
      makeMat(a.color, { roughness: 0.28, metalness: 0.12 })
    );
    mesh.position.set(...a.pos);
    group.add(mesh);
  }

  const bondMat = makeMat(0xcbd5e1, { roughness: 0.4, metalness: 0.35 });
  const up = new THREE.Vector3(0, 1, 0);
  for (const [ia, ib] of bonds) {
    const va = new THREE.Vector3(...atoms[ia].pos);
    const vb = new THREE.Vector3(...atoms[ib].pos);
    const diff = new THREE.Vector3().subVectors(vb, va);
    const len = diff.length();
    if (len > 0.001) {
      const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, len, 12), bondMat);
      cyl.position.copy(va).addScaledVector(diff, 0.5);
      cyl.quaternion.setFromUnitVectors(up, diff.clone().normalize());
      group.add(cyl);
    }
  }

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      group.rotation.y = t * 0.45;
      group.rotation.x = Math.sin(t * 0.9) * 0.14;
    },
  };
}

function buildSolarSystem(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const sun = new THREE.Mesh(
    new THREE.SphereGeometry(0.32, 24, 18),
    makeMat(0xf59e0b, { emissive: 0xf97316, emissiveIntensity: 0.65, roughness: 0.25 })
  );
  group.add(sun);

  const planetSpecs: Array<{ dist: number; size: number; color: number; speed: number; ringed?: boolean }> = [
    { dist: 0.52, size: 0.05, color: 0x94a3b8, speed: 3.1 },
    { dist: 0.72, size: 0.08, color: 0xfde047, speed: 2.3 },
    { dist: 0.95, size: 0.09, color: 0x3b82f6, speed: 1.7 },
    { dist: 1.18, size: 0.07, color: 0xef4444, speed: 1.3 },
    { dist: 1.48, size: 0.14, color: 0xfdba74, speed: 0.8, ringed: true },
  ];

  const orbitMat = makeMat(0x64748b, { roughness: 0.8 });
  const planets: Array<{ node: THREE.Group; dist: number; speed: number }> = [];

  for (const p of planetSpecs) {
    const orbitRing = new THREE.Mesh(new THREE.TorusGeometry(p.dist, 0.007, 6, 48), orbitMat);
    orbitRing.rotation.x = Math.PI / 2;
    group.add(orbitRing);

    const pNode = new THREE.Group();
    const pMesh = new THREE.Mesh(new THREE.SphereGeometry(p.size, 18, 14), makeMat(p.color, { roughness: 0.4 }));
    pNode.add(pMesh);
    if (p.ringed) {
      const satRing = new THREE.Mesh(
        new THREE.TorusGeometry(p.size * 1.7, 0.018, 6, 28),
        makeMat(0xfde68a, { roughness: 0.5 })
      );
      satRing.rotation.x = Math.PI / 2.4;
      pNode.add(satRing);
    }
    pNode.position.set(p.dist, 0, 0);
    group.add(pNode);
    planets.push({ node: pNode, dist: p.dist, speed: p.speed });
  }

  group.rotation.x = 0.35;

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      sun.rotation.y = t * 0.4;
      for (const p of planets) {
        const a = t * p.speed;
        p.node.position.set(p.dist * Math.cos(a), 0, p.dist * Math.sin(a));
      }
    },
  };
}

function buildWave(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const nx = 26;
  const nz = 10;
  const geo = new THREE.PlaneGeometry(2.2, 0.9, nx - 1, nz - 1);
  geo.rotateX(-Math.PI / 2);

  const waveMesh = new THREE.Mesh(
    geo,
    makeMat(0x0ea5e9, { roughness: 0.25, metalness: 0.25, side: THREE.DoubleSide })
  );
  group.add(waveMesh);

  const axisMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(0.015, 0.015, 2.35, 8),
    makeMat(0x94a3b8)
  );
  axisMesh.rotation.z = Math.PI / 2;
  group.add(axisMesh);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const pos = geo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < pos.count; i += 1) {
        const x = pos.getX(i);
        pos.setY(i, 0.32 * Math.sin(x * 3.8 - t * 4.0));
      }
      pos.needsUpdate = true;
      geo.computeVertexNormals();
    },
  };
}

function buildHeart(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const heartMat = makeMat(0xe11d48, { roughness: 0.32, metalness: 0.1 });
  const vent = new THREE.Mesh(new THREE.SphereGeometry(0.48, 22, 18), heartMat);
  vent.scale.set(0.85, 1.12, 0.78);
  group.add(vent);

  const atrL = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 14), makeMat(0xbe123c, { roughness: 0.35 }));
  atrL.position.set(-0.26, 0.38, -0.04);
  group.add(atrL);

  const atrR = new THREE.Mesh(new THREE.SphereGeometry(0.26, 16, 14), makeMat(0x9f1239, { roughness: 0.35 }));
  atrR.position.set(0.24, 0.38, -0.04);
  group.add(atrR);

  const aorta = new THREE.Mesh(
    new THREE.TorusGeometry(0.22, 0.08, 12, 24, Math.PI * 1.15),
    makeMat(0xef4444, { roughness: 0.3 })
  );
  aorta.position.set(0.02, 0.52, 0);
  aorta.rotation.z = Math.PI * 0.15;
  group.add(aorta);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const pulse = Math.pow(Math.sin(t * 4.8), 6) * 0.14;
      const s = 1 + pulse;
      vent.scale.set(0.85 * s, 1.12 * s * 1.04, 0.78 * s);
      atrL.scale.setScalar(1 - pulse * 0.45);
      atrR.scale.setScalar(1 - pulse * 0.45);
    },
  };
}

function createGearMesh(radius: number, teeth: number, thickness: number, color: number): THREE.Group {
  const gear = new THREE.Group();
  const mat = makeMat(color, { metalness: 0.72, roughness: 0.28 });
  const disc = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.85, radius * 0.85, thickness, 24), mat);
  disc.rotation.x = Math.PI / 2;
  gear.add(disc);

  const toothGeo = new THREE.BoxGeometry(radius * 0.22, radius * 0.25, thickness * 0.92);
  for (let i = 0; i < teeth; i += 1) {
    const a = (i / teeth) * Math.PI * 2;
    const tooth = new THREE.Mesh(toothGeo, mat);
    tooth.position.set(Math.cos(a) * radius * 0.92, Math.sin(a) * radius * 0.92, 0);
    tooth.rotation.z = a - Math.PI / 2;
    gear.add(tooth);
  }
  return gear;
}

function buildGearTrain(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const gear1 = createGearMesh(0.56, 12, 0.16, 0x94a3b8);
  gear1.position.set(-0.46, -0.1, 0);
  group.add(gear1);

  const gear2 = createGearMesh(0.38, 8, 0.16, 0xf59e0b);
  gear2.position.set(0.45, -0.1, 0);
  group.add(gear2);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      gear1.rotation.z = t * 1.8;
      gear2.rotation.z = -t * 1.8 * (12 / 8) + Math.PI / 8;
    },
  };
}

function buildCircuit(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const wireMat = makeMat(0xd97706, { metalness: 0.75, roughness: 0.25 });
  const wireTop = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.5, 10), wireMat);
  wireTop.rotation.z = Math.PI / 2;
  wireTop.position.set(0, 0.62, 0);
  group.add(wireTop);

  const wireBot = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.5, 10), wireMat);
  wireBot.rotation.z = Math.PI / 2;
  wireBot.position.set(0, -0.62, 0);
  group.add(wireBot);

  const wireL = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.24, 10), wireMat);
  wireL.position.set(-0.75, 0, 0);
  group.add(wireL);

  const wireR = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.24, 10), wireMat);
  wireR.position.set(0.75, 0, 0);
  group.add(wireR);

  const battery = new THREE.Mesh(
    new THREE.CylinderGeometry(0.13, 0.13, 0.42, 14),
    makeMat(0x1e293b, { metalness: 0.4, roughness: 0.4 })
  );
  battery.position.set(-0.75, 0, 0);
  group.add(battery);

  const resistor = new THREE.Mesh(
    new THREE.BoxGeometry(0.36, 0.14, 0.14),
    makeMat(0xfde68a, { roughness: 0.5 })
  );
  resistor.position.set(0, 0.62, 0);
  group.add(resistor);

  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 16, 12),
    makeMat(0x22c55e, { emissive: 0x22c55e, emissiveIntensity: 0.65, roughness: 0.2 })
  );
  led.position.set(0.75, 0, 0);
  group.add(led);

  const electrons: THREE.Mesh[] = [];
  const eGeo = new THREE.SphereGeometry(0.055, 10, 10);
  const eMat = makeMat(0xfef08a, { emissive: 0xfacc15, emissiveIntensity: 0.8 });
  for (let i = 0; i < 4; i += 1) {
    const e = new THREE.Mesh(eGeo, eMat);
    group.add(e);
    electrons.push(e);
  }

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const perim = 5.48;
      const speed = 1.7;
      electrons.forEach((e, idx) => {
        const d = (t * speed + idx * (perim / 4)) % perim;
        if (d < 1.24) {
          e.position.set(-0.75, -0.62 + d, 0);
        } else if (d < 2.74) {
          e.position.set(-0.75 + (d - 1.24), 0.62, 0);
        } else if (d < 3.98) {
          e.position.set(0.75, 0.62 - (d - 2.74), 0);
        } else {
          e.position.set(0.75 - (d - 3.98), -0.62, 0);
        }
      });
    },
  };
}

function buildSteelBall(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const radius = 0.58;
  const body = new THREE.Mesh(
    new THREE.SphereGeometry(radius, 36, 28),
    makeMat(0x22c55e, { metalness: 0.85, roughness: 0.2, emissive: 0x064e3b, emissiveIntensity: 0.22 })
  );
  group.add(body);

  const darkBandMat = makeMat(0x14532d, { metalness: 0.9, roughness: 0.3 });
  const eqBand = new THREE.Mesh(new THREE.TorusGeometry(radius + 0.008, 0.025, 10, 48), darkBandMat);
  eqBand.rotation.x = Math.PI / 2;
  group.add(eqBand);

  const mxBand = new THREE.Mesh(new THREE.TorusGeometry(radius + 0.008, 0.025, 10, 48), darkBandMat);
  mxBand.rotation.y = Math.PI / 2;
  group.add(mxBand);

  const mzBand = new THREE.Mesh(new THREE.TorusGeometry(radius + 0.008, 0.025, 10, 48), darkBandMat);
  group.add(mzBand);

  const medallionMat = makeMat(0x86efac, { metalness: 0.92, roughness: 0.16 });
  const cardinals: Array<[number, number, number]> = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
  ];
  const zAxis = new THREE.Vector3(0, 0, 1);
  for (const [nx, ny, nz] of cardinals) {
    const dir = new THREE.Vector3(nx, ny, nz);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.026, 8, 24), medallionMat);
    ring.position.copy(dir).multiplyScalar(radius - 0.01);
    ring.quaternion.setFromUnitVectors(zAxis, dir);
    group.add(ring);
  }

  return {
    group,
    isSteelBall: true,
    updateInternalAnimation: (t: number) => {
      group.rotation.x = 0.18 * Math.sin(t * 1.4);
    },
  };
}

function buildElectricBulb(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  // Translucent outer glass dome + tapered lower neck
  const glassMat = makeMat(0xdff4ff, {
    transparent: true,
    opacity: 0.38,
    depthWrite: false,
    roughness: 0.12,
    metalness: 0.08,
    emissive: 0x000000,
    emissiveIntensity: 0,
    side: THREE.DoubleSide,
  });

  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.46, 28, 22), glassMat);
  dome.position.set(0, 0.24, 0);
  dome.userData.glowRole = 'glass';
  dome.renderOrder = 2;
  group.add(dome);

  const glassNeck = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.2, 0.26, 24), glassMat);
  glassNeck.position.set(0, -0.14, 0);
  glassNeck.userData.glowRole = 'glass';
  glassNeck.renderOrder = 2;
  group.add(glassNeck);

  // Brass collar
  const collarMat = makeMat(0xd4a84f, { metalness: 0.75, roughness: 0.28 });
  const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.21, 0.23, 0.1, 24), collarMat);
  collar.position.set(0, -0.3, 0);
  collar.userData.skipColorTint = true;
  group.add(collar);

  // Ribbed Edison metal screw base
  const screwMat = makeMat(0xb8c2cc, { metalness: 0.85, roughness: 0.28 });
  const screwCore = new THREE.Mesh(new THREE.CylinderGeometry(0.19, 0.17, 0.28, 24), screwMat);
  screwCore.position.set(0, -0.49, 0);
  screwCore.userData.skipColorTint = true;
  group.add(screwCore);

  const ribGeo = new THREE.TorusGeometry(0.195, 0.022, 10, 24);
  for (const ry of [-0.39, -0.46, -0.53, -0.6]) {
    const rib = new THREE.Mesh(ribGeo, screwMat);
    rib.rotation.x = Math.PI / 2;
    rib.position.set(0, ry, 0);
    rib.userData.skipColorTint = true;
    group.add(rib);
  }

  // Insulating ceramic cone + bottom contact
  const insulator = new THREE.Mesh(
    new THREE.CylinderGeometry(0.14, 0.08, 0.07, 18),
    makeMat(0x1e293b, { metalness: 0.12, roughness: 0.65 })
  );
  insulator.position.set(0, -0.66, 0);
  insulator.userData.skipColorTint = true;
  group.add(insulator);

  const contact = new THREE.Mesh(
    new THREE.SphereGeometry(0.06, 14, 10),
    makeMat(0xd4a84f, { metalness: 0.85, roughness: 0.25 })
  );
  contact.position.set(0, -0.71, 0);
  contact.userData.skipColorTint = true;
  group.add(contact);

  // Internal glass support stem
  const stem = new THREE.Mesh(
    new THREE.CylinderGeometry(0.045, 0.065, 0.34, 12),
    makeMat(0xcbd5e1, { transparent: true, opacity: 0.55, roughness: 0.18, metalness: 0.05 })
  );
  stem.position.set(0, -0.02, 0);
  stem.userData.skipColorTint = true;
  group.add(stem);

  // Dual lead wires / electrodes
  const leadMat = makeMat(0x64748b, { metalness: 0.8, roughness: 0.3 });
  const leadGeo = new THREE.CylinderGeometry(0.018, 0.018, 0.36, 8);
  const leadL = new THREE.Mesh(leadGeo, leadMat);
  leadL.position.set(-0.085, 0.21, 0);
  leadL.rotation.z = 0.28;
  leadL.userData.skipColorTint = true;
  group.add(leadL);

  const leadR = new THREE.Mesh(leadGeo, leadMat);
  leadR.position.set(0.085, 0.21, 0);
  leadR.rotation.z = -0.28;
  leadR.userData.skipColorTint = true;
  group.add(leadR);

  // Coiled tungsten filament
  const filamentPoints: THREE.Vector3[] = [];
  const coilSteps = 44;
  const turns = 6;
  for (let i = 0; i <= coilSteps; i += 1) {
    const u = i / coilSteps;
    const x = -0.14 + u * 0.28;
    const arch = Math.sin(u * Math.PI) * 0.07;
    const theta = u * turns * Math.PI * 2;
    const y = 0.35 + arch + Math.sin(theta) * 0.032;
    const z = Math.cos(theta) * 0.032;
    filamentPoints.push(new THREE.Vector3(x, y, z));
  }
  const filamentCurve = new THREE.CatmullRomCurve3(filamentPoints);
  const filamentMat = makeMat(0xf59e0b, {
    emissive: 0x000000,
    emissiveIntensity: 0,
    roughness: 0.28,
    metalness: 0.35,
  });
  const filament = new THREE.Mesh(new THREE.TubeGeometry(filamentCurve, 64, 0.014, 8, false), filamentMat);
  filament.name = 'bulb_filament';
  filament.userData.glowRole = 'filament';
  filament.userData.skipColorTint = true;
  group.add(filament);

  return {
    group,
    isSteelBall: false,
  };
}

function buildCat(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const furMat = makeMat(0xd97706, { roughness: 0.65, metalness: 0.05 });
  const bellyMat = makeMat(0xfef3c7, { roughness: 0.7, metalness: 0.04 });
  const earInnerMat = makeMat(0xfda4af, { roughness: 0.6 });
  const noseMat = makeMat(0xf43f5e, { roughness: 0.35 });
  const eyeMat = makeMat(0x0f172a, { roughness: 0.2, metalness: 0.15 });

  // Torso
  const torso = new THREE.Mesh(new THREE.SphereGeometry(0.32, 20, 16), furMat);
  torso.scale.set(0.88, 0.82, 1.45);
  torso.position.set(0, 0.02, -0.02);
  group.add(torso);

  const chest = new THREE.Mesh(new THREE.SphereGeometry(0.2, 16, 12), bellyMat);
  chest.scale.set(0.85, 0.9, 0.7);
  chest.position.set(0, -0.02, 0.28);
  chest.userData.skipColorTint = true;
  group.add(chest);

  // 4 legs + paws
  const legGeo = new THREE.CylinderGeometry(0.072, 0.058, 0.36, 12);
  const pawGeo = new THREE.SphereGeometry(0.068, 12, 10);
  const legCoords: Array<[number, number]> = [
    [-0.17, 0.24],
    [0.17, 0.24],
    [-0.17, -0.26],
    [0.17, -0.26],
  ];
  for (const [lx, lz] of legCoords) {
    const leg = new THREE.Mesh(legGeo, furMat);
    leg.position.set(lx, -0.24, lz);
    group.add(leg);

    const paw = new THREE.Mesh(pawGeo, bellyMat);
    paw.scale.set(1, 0.65, 1.15);
    paw.position.set(lx, -0.42, lz + 0.02);
    paw.userData.skipColorTint = true;
    group.add(paw);
  }

  // Head group pivoted at neck
  const headGroup = new THREE.Group();
  headGroup.name = 'cat_head_p0';
  headGroup.userData.animRole = 'head';
  headGroup.position.set(0, 0.25, 0.42);

  const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.23, 20, 16), furMat);
  headGroup.add(cranium);

  const snout = new THREE.Mesh(new THREE.SphereGeometry(0.105, 14, 12), bellyMat);
  snout.scale.set(1.1, 0.8, 0.9);
  snout.position.set(0, -0.05, 0.19);
  snout.userData.skipColorTint = true;
  headGroup.add(snout);

  const nose = new THREE.Mesh(new THREE.SphereGeometry(0.036, 12, 10), noseMat);
  nose.position.set(0, -0.02, 0.28);
  nose.userData.skipColorTint = true;
  headGroup.add(nose);

  const eyeGeo = new THREE.SphereGeometry(0.034, 12, 10);
  for (const ex of [-0.085, 0.085]) {
    const eye = new THREE.Mesh(eyeGeo, eyeMat);
    eye.position.set(ex, 0.05, 0.2);
    eye.userData.skipColorTint = true;
    headGroup.add(eye);
  }

  // Pointed ears
  const earGeo = new THREE.ConeGeometry(0.075, 0.17, 12);
  const innerEarGeo = new THREE.ConeGeometry(0.042, 0.11, 10);

  const earL = new THREE.Group();
  earL.name = 'ear_l_p0';
  earL.userData.animRole = 'ear';
  earL.position.set(-0.13, 0.19, 0.02);
  earL.rotation.z = 0.22;
  const earLOuter = new THREE.Mesh(earGeo, furMat);
  const earLInner = new THREE.Mesh(innerEarGeo, earInnerMat);
  earLInner.position.set(0, -0.01, 0.03);
  earLInner.userData.skipColorTint = true;
  earL.add(earLOuter, earLInner);
  headGroup.add(earL);

  const earR = new THREE.Group();
  earR.name = 'ear_r_p0';
  earR.userData.animRole = 'ear';
  earR.position.set(0.13, 0.19, 0.02);
  earR.rotation.z = -0.22;
  const earROuter = new THREE.Mesh(earGeo, furMat);
  const earRInner = new THREE.Mesh(innerEarGeo, earInnerMat);
  earRInner.position.set(0, -0.01, 0.03);
  earRInner.userData.skipColorTint = true;
  earR.add(earROuter, earRInner);
  headGroup.add(earR);

  group.add(headGroup);

  // Curved tail group pivoted at rear torso
  const tailGroup = new THREE.Group();
  tailGroup.name = 'cat_tail_p0';
  tailGroup.userData.animRole = 'tail';
  tailGroup.position.set(0, 0.08, -0.44);

  const tailCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.08, -0.2),
    new THREE.Vector3(0, 0.28, -0.3),
    new THREE.Vector3(0, 0.44, -0.22),
  ]);
  const tailMesh = new THREE.Mesh(new THREE.TubeGeometry(tailCurve, 20, 0.042, 10, false), furMat);
  tailGroup.add(tailMesh);
  group.add(tailGroup);

  return {
    group,
    isSteelBall: false,
  };
}

function buildApple(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  // 5-lobed dimpled apple body
  const bodyGeo = new THREE.SphereGeometry(0.52, 32, 24);
  const pos = bodyGeo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i += 1) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    const rHoriz = Math.hypot(x, z);
    const angle = Math.atan2(z, x);
    // Subtle 5-lobe symmetry + top/bottom dimple + slight taper toward bottom
    const lobe = 1 + 0.045 * Math.cos(5 * angle) * (0.5 + 0.5 * (y / 0.52));
    const taper = 1 + 0.12 * (y / 0.52);
    x *= lobe * taper;
    z *= lobe * taper;
    if (rHoriz < 0.24) {
      const crown = Math.cos((rHoriz / 0.24) * Math.PI * 0.5);
      if (y > 0.2) y -= 0.14 * crown;
      if (y < -0.2) y += 0.08 * crown;
    }
    y *= 0.94;
    pos.setXYZ(i, x, y, z);
  }
  pos.needsUpdate = true;
  bodyGeo.computeVertexNormals();

  const appleBody = new THREE.Mesh(
    bodyGeo,
    makeMat(0xef4444, { roughness: 0.28, metalness: 0.06 })
  );
  appleBody.name = 'apple_body';
  group.add(appleBody);

  // Curved brown woody stem
  const stemCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.36, 0),
    new THREE.Vector3(0.02, 0.5, 0.02),
    new THREE.Vector3(0.08, 0.64, 0.03),
  ]);
  const curvedStem = new THREE.Mesh(
    new THREE.TubeGeometry(stemCurve, 14, 0.032, 10, false),
    makeMat(0x6b4423, { roughness: 0.78, metalness: 0.04 })
  );
  curvedStem.name = 'curved_stem';
  curvedStem.userData.skipColorTint = true;
  group.add(curvedStem);

  // Leaf + midvein
  const leafGroup = new THREE.Group();
  leafGroup.position.set(0.04, 0.53, 0.02);
  leafGroup.rotation.set(0.25, 0.3, -0.55);

  const leafMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.18, 16, 12),
    makeMat(0x22c55e, { roughness: 0.42, metalness: 0.04 })
  );
  leafMesh.name = 'apple_leaf';
  leafMesh.scale.set(1.2, 0.14, 0.52);
  leafMesh.position.set(0.16, 0, 0);
  leafMesh.userData.skipColorTint = true;
  leafGroup.add(leafMesh);

  const veinMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(0.01, 0.006, 0.34, 8),
    makeMat(0x15803d, { roughness: 0.5 })
  );
  veinMesh.name = 'leaf_midvein';
  veinMesh.rotation.z = Math.PI / 2;
  veinMesh.position.set(0.16, 0.018, 0);
  veinMesh.userData.skipColorTint = true;
  leafGroup.add(veinMesh);

  group.add(leafGroup);

  return {
    group,
    isSteelBall: false,
  };
}

function buildElectricMotor(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const statorMat = makeMat(0x2563eb, { metalness: 0.55, roughness: 0.35 });
  const darkMetalMat = makeMat(0x334155, { metalness: 0.65, roughness: 0.35 });
  const steelMat = makeMat(0xcbd5e1, { metalness: 0.85, roughness: 0.22 });

  // Stator housing along Z
  const stator = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.38, 0.78, 24), statorMat);
  stator.rotation.x = Math.PI / 2;
  stator.name = 'stator';
  group.add(stator);

  // Cooling fins
  for (let i = -3; i <= 3; i += 1) {
    const fin = new THREE.Mesh(new THREE.TorusGeometry(0.39, 0.02, 8, 24), statorMat);
    fin.position.set(0, 0, i * 0.09);
    group.add(fin);
  }

  // End bells
  for (const ez of [-0.41, 0.41]) {
    const bell = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.38, 0.08, 24), darkMetalMat);
    bell.rotation.x = Math.PI / 2;
    bell.position.set(0, 0, ez);
    bell.userData.skipColorTint = true;
    group.add(bell);
  }

  // Mounting feet
  for (const fx of [-0.26, 0.26]) {
    const foot = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.12, 0.72), darkMetalMat);
    foot.position.set(fx, -0.38, 0);
    foot.userData.skipColorTint = true;
    group.add(foot);
  }

  // Top junction box + status indicator LED
  const jbox = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.16, 0.26), darkMetalMat);
  jbox.name = 'jbox';
  jbox.position.set(0, 0.44, 0);
  jbox.userData.skipColorTint = true;
  group.add(jbox);

  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.045, 12, 10),
    makeMat(0x166534, { emissive: 0x000000, emissiveIntensity: 0, roughness: 0.25 })
  );
  led.name = 'motor_indicator_led';
  led.position.set(0, 0.53, 0.08);
  led.userData.glowRole = 'indicator';
  led.userData.skipColorTint = true;
  group.add(led);

  // Articulated rotor pivot (shaft + cooling fan/pulley hub)
  const rotorPivot = new THREE.Group();
  rotorPivot.name = 'rotor_pivot';
  rotorPivot.userData.animRole = 'rotor';
  rotorPivot.userData.spinAxis = 'z';

  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 1.24, 18), steelMat);
  shaft.rotation.x = Math.PI / 2;
  shaft.name = 'shaft';
  shaft.userData.skipColorTint = true;
  rotorPivot.add(shaft);

  const pulley = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 0.09, 18), darkMetalMat);
  pulley.rotation.x = Math.PI / 2;
  pulley.position.set(0, 0, 0.54);
  pulley.userData.skipColorTint = true;
  rotorPivot.add(pulley);

  const bladeMat = makeMat(0xf59e0b, { metalness: 0.45, roughness: 0.35 });
  for (let i = 0; i < 4; i += 1) {
    const finBlade = new THREE.Mesh(new THREE.BoxGeometry(0.045, 0.34, 0.03), bladeMat);
    finBlade.rotation.z = (i * Math.PI) / 4;
    finBlade.position.set(0, 0, 0.56);
    finBlade.userData.skipColorTint = true;
    rotorPivot.add(finBlade);
  }

  group.add(rotorPivot);

  return {
    group,
    isSteelBall: false,
  };
}

function buildWindTurbine(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const bodyMat = makeMat(0xf1f5f9, { roughness: 0.35, metalness: 0.15 });
  const baseMat = makeMat(0x475569, { roughness: 0.5, metalness: 0.3 });

  const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.36, 0.08, 20), baseMat);
  pad.position.set(0, -0.78, 0);
  pad.userData.skipColorTint = true;
  group.add(pad);

  const tower = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.11, 1.38, 20), bodyMat);
  tower.name = 'tower';
  tower.position.set(0, -0.05, 0);
  group.add(tower);

  const nacelle = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.18, 0.36), bodyMat);
  nacelle.name = 'nacelle';
  nacelle.position.set(0, 0.66, -0.02);
  group.add(nacelle);

  // Articulated rotor assembly at front of nacelle
  const rotorPivot = new THREE.Group();
  rotorPivot.name = 'rotor_pivot';
  rotorPivot.userData.animRole = 'rotor';
  rotorPivot.userData.spinAxis = 'z';
  rotorPivot.position.set(0, 0.66, 0.2);

  const hub = new THREE.Mesh(new THREE.SphereGeometry(0.09, 16, 12), bodyMat);
  hub.name = 'hub';
  rotorPivot.add(hub);

  const bladeGeo = new THREE.BoxGeometry(0.065, 0.56, 0.022);
  for (let i = 0; i < 3; i += 1) {
    const angle = (i * Math.PI * 2) / 3;
    const arm = new THREE.Group();
    arm.rotation.z = angle;
    const blade = new THREE.Mesh(bladeGeo, bodyMat);
    blade.name = `blade_${i}`;
    blade.position.set(0, 0.3, 0);
    blade.rotation.y = 0.18;
    arm.add(blade);
    rotorPivot.add(arm);
  }

  group.add(rotorPivot);

  return {
    group,
    isSteelBall: false,
  };
}

function buildFan(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const bodyMat = makeMat(0x64748b, { metalness: 0.45, roughness: 0.35 });
  const cageMat = makeMat(0x94a3b8, { metalness: 0.6, roughness: 0.3 });
  const bladeMat = makeMat(0x38bdf8, { metalness: 0.25, roughness: 0.35 });

  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.35, 0.08, 24), bodyMat);
  base.name = 'base';
  base.position.set(0, -0.62, 0);
  group.add(base);

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.06, 0.62, 16), bodyMat);
  neck.name = 'neck';
  neck.position.set(0, -0.28, 0);
  group.add(neck);

  const cage = new THREE.Mesh(new THREE.TorusGeometry(0.48, 0.032, 12, 36), cageMat);
  cage.name = 'cage';
  cage.position.set(0, 0.24, 0);
  cage.userData.skipColorTint = true;
  group.add(cage);

  const rearMotor = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.18, 16), bodyMat);
  rearMotor.rotation.x = Math.PI / 2;
  rearMotor.position.set(0, 0.24, -0.09);
  group.add(rearMotor);

  const rotorPivot = new THREE.Group();
  rotorPivot.name = 'rotor_pivot';
  rotorPivot.userData.animRole = 'rotor';
  rotorPivot.userData.spinAxis = 'z';
  rotorPivot.position.set(0, 0.24, 0.02);

  const centerHub = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.07, 16), bodyMat);
  centerHub.rotation.x = Math.PI / 2;
  centerHub.userData.skipColorTint = true;
  rotorPivot.add(centerHub);

  const bladeGeo = new THREE.BoxGeometry(0.14, 0.36, 0.018);
  for (let i = 0; i < 4; i += 1) {
    const arm = new THREE.Group();
    arm.rotation.z = (i * Math.PI) / 2;
    const blade = new THREE.Mesh(bladeGeo, bladeMat);
    blade.name = `fan_blade_${i}`;
    blade.position.set(0, 0.22, 0);
    blade.rotation.y = 0.32;
    arm.add(blade);
    rotorPivot.add(arm);
  }

  group.add(rotorPivot);

  return {
    group,
    isSteelBall: false,
  };
}

function buildDeskLamp(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const bodyMat = makeMat(0x334155, { metalness: 0.45, roughness: 0.38 });
  const stemMat = makeMat(0x94a3b8, { metalness: 0.72, roughness: 0.26 });

  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.36, 0.08, 24), bodyMat);
  base.name = 'base';
  base.position.set(0, -0.56, 0);
  group.add(base);

  const lowerStem = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.038, 0.68, 12), stemMat);
  lowerStem.position.set(0, -0.2, -0.06);
  lowerStem.rotation.x = -0.18;
  lowerStem.userData.skipColorTint = true;
  group.add(lowerStem);

  const upperArm = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.032, 0.44, 12), stemMat);
  upperArm.position.set(0, 0.28, 0.06);
  upperArm.rotation.x = 0.52;
  upperArm.userData.skipColorTint = true;
  group.add(upperArm);

  const shadeGroup = new THREE.Group();
  shadeGroup.position.set(0, 0.44, 0.24);
  shadeGroup.rotation.x = 0.45;

  const shade = new THREE.Mesh(
    new THREE.ConeGeometry(0.32, 0.36, 24, 1, true),
    makeMat(0x2563eb, { roughness: 0.35, metalness: 0.25, side: THREE.DoubleSide })
  );
  shade.name = 'shade';
  shade.userData.glowRole = 'glass';
  shadeGroup.add(shade);

  const innerBulb = new THREE.Mesh(
    new THREE.SphereGeometry(0.11, 16, 12),
    makeMat(0xfef3c7, { emissive: 0x000000, emissiveIntensity: 0, roughness: 0.25 })
  );
  innerBulb.name = 'lamp_inner_bulb';
  innerBulb.position.set(0, -0.06, 0);
  innerBulb.userData.glowRole = 'filament';
  innerBulb.userData.skipColorTint = true;
  shadeGroup.add(innerBulb);

  group.add(shadeGroup);

  return {
    group,
    isSteelBall: false,
  };
}

function buildCandle(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const waxMat = makeMat(0xfef3c7, { roughness: 0.62, metalness: 0.04 });
  const candleBody = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.25, 0.86, 24), waxMat);
  candleBody.name = 'candle_body';
  candleBody.position.set(0, -0.14, 0);
  group.add(candleBody);

  const dripRim = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.038, 10, 24), waxMat);
  dripRim.rotation.x = Math.PI / 2;
  dripRim.position.set(0, 0.28, 0);
  group.add(dripRim);

  const holder = new THREE.Mesh(
    new THREE.CylinderGeometry(0.32, 0.34, 0.06, 24),
    makeMat(0xd4a84f, { metalness: 0.78, roughness: 0.26 })
  );
  holder.position.set(0, -0.6, 0);
  holder.userData.skipColorTint = true;
  group.add(holder);

  const wick = new THREE.Mesh(
    new THREE.CylinderGeometry(0.014, 0.016, 0.14, 8),
    makeMat(0x1e293b, { roughness: 0.9 })
  );
  wick.name = 'candle_wick';
  wick.position.set(0, 0.35, 0);
  wick.userData.skipColorTint = true;
  group.add(wick);

  const flameGroup = new THREE.Group();
  flameGroup.name = 'candle_flame';
  flameGroup.userData.animRole = 'flame';
  flameGroup.position.set(0, 0.42, 0);

  const outerFlame = new THREE.Mesh(
    new THREE.SphereGeometry(0.085, 16, 12),
    makeMat(0xf97316, {
      emissive: 0x000000,
      emissiveIntensity: 0,
      roughness: 0.2,
      transparent: true,
      opacity: 0.9,
    })
  );
  outerFlame.scale.set(0.75, 1.85, 0.75);
  outerFlame.position.set(0, 0.13, 0);
  outerFlame.userData.glowRole = 'filament';
  outerFlame.userData.skipColorTint = true;
  flameGroup.add(outerFlame);

  const innerFlame = new THREE.Mesh(
    new THREE.SphereGeometry(0.045, 12, 10),
    makeMat(0xfef08a, { emissive: 0x000000, emissiveIntensity: 0, roughness: 0.15 })
  );
  innerFlame.scale.set(0.7, 1.5, 0.7);
  innerFlame.position.set(0, 0.1, 0);
  innerFlame.userData.glowRole = 'filament';
  innerFlame.userData.skipColorTint = true;
  flameGroup.add(innerFlame);

  group.add(flameGroup);

  return {
    group,
    isSteelBall: false,
  };
}

function buildFallbackConceptModel(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:fallback:${concept}`;

  const core = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.54, 1),
    makeMat(0x3b82f6, { metalness: 0.35, roughness: 0.35 })
  );
  group.add(core);

  const wire = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.64, 1),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true })
  );
  group.add(wire);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      wire.rotation.y = -t * 0.4;
    },
  };
}

export function buildProceduralModel(concept: string): ProceduralBuildResult {
  const lower = concept.trim().toLowerCase();

  if (
    matchesWordPhrase(lower, 'electric bulb') ||
    matchesWordPhrase(lower, 'light bulb') ||
    matchesWordPhrase(lower, 'incandescent bulb') ||
    matchesWordPhrase(lower, 'lamp bulb') ||
    matchesWordPhrase(lower, 'lightbulb') ||
    matchesWordPhrase(lower, 'bulb')
  ) {
    return buildElectricBulb(concept);
  }
  if (
    matchesWordPhrase(lower, 'electric motor') ||
    matchesWordPhrase(lower, 'induction motor') ||
    matchesWordPhrase(lower, 'ac motor') ||
    matchesWordPhrase(lower, 'electromotor') ||
    matchesWordPhrase(lower, 'drive motor') ||
    matchesWordPhrase(lower, 'motor')
  ) {
    return buildElectricMotor(concept);
  }
  if (
    matchesWordPhrase(lower, 'wind turbine') ||
    matchesWordPhrase(lower, 'wind_turbine') ||
    matchesWordPhrase(lower, 'wind generator') ||
    matchesWordPhrase(lower, 'wind mill') ||
    matchesWordPhrase(lower, 'windmill') ||
    matchesWordPhrase(lower, 'renewable energy turbine')
  ) {
    return buildWindTurbine(concept);
  }
  if (
    matchesWordPhrase(lower, 'desk lamp') ||
    matchesWordPhrase(lower, 'table lamp') ||
    matchesWordPhrase(lower, 'reading lamp') ||
    matchesWordPhrase(lower, 'study light') ||
    matchesWordPhrase(lower, 'task light') ||
    matchesWordPhrase(lower, 'lamp')
  ) {
    return buildDeskLamp(concept);
  }
  if (
    matchesWordPhrase(lower, 'ceiling fan') ||
    matchesWordPhrase(lower, 'desk fan') ||
    matchesWordPhrase(lower, 'table fan') ||
    matchesWordPhrase(lower, 'electric fan') ||
    matchesWordPhrase(lower, 'cooling fan') ||
    matchesWordPhrase(lower, 'fan')
  ) {
    return buildFan(concept);
  }
  if (
    matchesWordPhrase(lower, 'candle') ||
    matchesWordPhrase(lower, 'wax candle') ||
    matchesWordPhrase(lower, 'birthday candle')
  ) {
    return buildCandle(concept);
  }
  if (
    matchesWordPhrase(lower, 'apple') ||
    matchesWordPhrase(lower, 'red apple') ||
    matchesWordPhrase(lower, 'green apple')
  ) {
    return buildApple(concept);
  }
  if (
    matchesWordPhrase(lower, 'cat') ||
    matchesWordPhrase(lower, 'kitty') ||
    matchesWordPhrase(lower, 'kitten')
  ) {
    return buildCat(concept);
  }
  if (lower.includes('steel ball') || lower.includes('steel_ball') || lower === 'gyro' || lower.includes('jojo')) {
    return buildSteelBall(concept);
  }
  if (matchesWordPhrase(lower, 'atom')) {
    return buildAtom(concept);
  }
  if (
    matchesWordPhrase(lower, 'water') ||
    matchesWordPhrase(lower, 'h2o') ||
    matchesWordPhrase(lower, 'co2') ||
    matchesWordPhrase(lower, 'carbon dioxide') ||
    matchesWordPhrase(lower, 'methane') ||
    matchesWordPhrase(lower, 'ch4') ||
    matchesWordPhrase(lower, 'molecule')
  ) {
    return buildMolecule(concept);
  }
  if (matchesWordPhrase(lower, 'solar system')) {
    return buildSolarSystem(concept);
  }
  if (matchesWordPhrase(lower, 'wave')) {
    return buildWave(concept);
  }
  if (matchesWordPhrase(lower, 'heart')) {
    return buildHeart(concept);
  }
  if (matchesWordPhrase(lower, 'gear') || matchesWordPhrase(lower, 'gear train') || matchesWordPhrase(lower, 'planetary gear') || matchesWordPhrase(lower, 'mechanical')) {
    return buildGearTrain(concept);
  }
  if (matchesWordPhrase(lower, 'circuit') || matchesWordPhrase(lower, 'electrical circuit')) {
    return buildCircuit(concept);
  }
  return buildFallbackConceptModel(concept);
}
