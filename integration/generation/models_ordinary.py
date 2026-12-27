"""
integration/generation/models_ordinary.py — Procedural 3D Construction & Retrieval for Real-World Objects.

Provides:
- Retrieval of real local 3D assets (.glb / .obj) from local asset library.
- Procedural parametric construction of common objects:
  - Apple (dimpled spherical body, indentation, curved stem, leaf blade)
  - Chair (cushioned seat, 4 tapered legs, backrest with spindles)
  - Car (chassis body, cabin canopy, 4 wheels with rims, headlights)
  - Tree (textured trunk, tiered volumetric foliage canopies)
  - Cup / Mug (cylindrical hollow vessel, curved handle)
  - Book (hardcover binding, spine, page block)
  - Dog (anatomical quadruped: torso, neck, head, snout, ears, 4 limbs, animated wagging tail)
  - Person (stylized humanoid mannequin with articulating limbs)
  - Useful geometric showcase fallback for uncatalogued objects.
"""

from __future__ import annotations

import math
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np

from integration.generation.geometry_primitives import (
    create_box,
    create_cylinder,
    create_torus,
    create_uv_sphere,
)
from integration.generation.model3d import (
    Material3D,
    Mesh3D,
    Model3D,
    ModelNode3D,
    load_glb,
    load_obj,
)


class OrdinaryObject3DBuilder:
    """Builds or retrieves renderable 3D models for everyday objects."""

    def __init__(self, model_library_dir: Union[str, Path] = "assets/models",
                 allowed_licenses=None, allow_unknown_license: bool = False) -> None:
        self.library_dir = Path(model_library_dir)
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_licenses = ({str(x).casefold() for x in allowed_licenses}
                                 if allowed_licenses is not None else None)
        self.allow_unknown_license = allow_unknown_license

    def find_local_asset(self, concept: str) -> Optional[Model3D]:
        """Checks for existing .glb or .obj 3D asset in the local model library."""
        clean_name = concept.strip().lower().replace(" ", "_")
        for ext, loader in ((".glb", load_glb), (".obj", load_obj)):
            cand = self.library_dir / f"{clean_name}{ext}"
            if cand.is_file():
                try:
                    if ext == ".glb":
                        sidecar = cand.with_suffix(".json")
                        metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
                        license_value = metadata.get("license") if isinstance(metadata, dict) else None
                        license_key = str(license_value).strip().casefold() if license_value else None
                        if license_key is None and not self.allow_unknown_license:
                            continue
                        if self.allowed_licenses is not None and license_key not in self.allowed_licenses:
                            continue
                    model = loader(cand)
                    if ext == ".glb":
                        model.metadata.update({
                            "asset_source": str(cand),
                            "license": metadata.get("license"),
                            "source": metadata.get("source"),
                            "author": metadata.get("author"),
                            "attribution": metadata.get("attribution"),
                        })
                    model.concept = concept
                    return model
                except Exception:
                    pass
        return None

    @staticmethod
    def _matches_word_phrase(clean: str, phrase: str) -> bool:
        return bool(re.search(rf"(?:^|[^a-z0-9]){re.escape(phrase)}(?:$|[^a-z0-9])", clean))

    def build_or_retrieve(self, concept: str) -> Model3D:
        """Retrieves from library or constructs procedural 3D model."""
        # 1. Check local file library
        local_model = self.find_local_asset(concept)
        if local_model is not None:
            return local_model

        # 2. Procedural construction (word-boundary matched, multi-word phrases prioritized)
        clean = " ".join(concept.strip().lower().replace("_", " ").replace("-", " ").split())
        m = self._matches_word_phrase
        if any(m(clean, p) for p in ("electric bulb", "light bulb", "incandescent bulb", "lamp bulb", "lightbulb", "bulb")):
            return self._build_electric_bulb(concept)
        elif any(m(clean, p) for p in ("candle", "wax candle", "birthday candle")):
            return self._build_candle(concept)
        elif any(m(clean, p) for p in ("electric motor", "induction motor", "ac motor", "electromotor", "drive motor", "motor")):
            return self._build_electric_motor(concept)
        elif any(m(clean, p) for p in ("wind turbine", "wind generator", "wind mill", "windmill", "renewable energy turbine")):
            return self._build_wind_turbine(concept)
        elif any(m(clean, p) for p in ("desk fan", "table fan", "electric fan", "cooling fan", "ceiling fan", "fan")):
            return self._build_fan(concept)
        elif any(m(clean, p) for p in ("desk lamp", "table lamp", "reading lamp", "study light", "task light", "lamp")):
            return self._build_desk_lamp(concept)
        elif any(m(clean, p) for p in ("kitty cat", "domestic cat", "cat", "kitty", "kitten", "feline")):
            return self._build_cat(concept)
        elif m(clean, "apple") or m(clean, "fruit"):
            return self._build_apple(concept)
        elif m(clean, "chair") or m(clean, "seat") or m(clean, "armchair") or m(clean, "stool"):
            return self._build_chair(concept)
        elif any(m(clean, p) for p in ("sports car", "race car", "car", "vehicle", "automobile", "sedan", "suv", "truck", "ferrari")):
            return self._build_car(concept)
        elif m(clean, "tree") or m(clean, "plant") or m(clean, "oak") or m(clean, "pine"):
            return self._build_tree(concept)
        elif any(m(clean, p) for p in ("coffee mug", "coffee cup", "tea cup", "cup", "mug")):
            return self._build_cup(concept)
        elif any(m(clean, p) for p in ("book", "manual", "notebook", "textbook")):
            return self._build_book(concept)
        elif any(m(clean, p) for p in ("dog", "puppy", "puppies", "doggy", "hound", "canine")):
            return self._build_dog(concept)
        elif any(m(clean, p) for p in ("person", "human", "avatar", "man", "woman")):
            return self._build_person(concept)
        elif any(m(clean, p) for p in ("steel ball", "jojo", "gyro")):
            return self._build_steel_ball(concept)
        else:
            return self._build_generic_fallback(concept)

    # -----------------------------------------------------------------------
    # Procedural Object Builders
    # -----------------------------------------------------------------------

   
    def _build_apple(self, concept: str) -> Model3D:
        root = ModelNode3D(name="apple_root")

        # ---------------------------------------------------------------
        # Apple body: rounded shape with subtle lobes and recessed crown.
        # ---------------------------------------------------------------
        body = create_uv_sphere(
            radius=0.72,
            lat_segs=28,
            lon_segs=40,
            color=(32, 42, 190),
            name="apple_body",
        )

        v = body.vertices
        x = v[:, 0].copy()
        y = v[:, 1].copy()
        z = v[:, 2].copy()

        radial = np.sqrt(x * x + z * z)
        angle = np.arctan2(z, x)

        # Five subtle lobes around the apple.
        lobe = 1.0 + 0.035 * np.cos(5.0 * angle) * np.clip(
            radial / 0.72, 0.0, 1.0
        )
        v[:, 0] = x * lobe
        v[:, 2] = z * lobe

        # Fuller shoulders and gently tapered lower body.
        shoulder = 1.0 + 0.10 * np.exp(-((y - 0.18) / 0.24) ** 2)
        lower_taper = 1.0 - 0.07 * np.exp(-((y + 0.38) / 0.20) ** 2)
        v[:, 0] *= shoulder * lower_taper
        v[:, 2] *= shoulder * lower_taper

        # Recessed crown.
        top_mask = y > 0.42
        top_amount = np.clip((y[top_mask] - 0.42) / 0.30, 0.0, 1.0)
        v[top_mask, 1] -= 0.12 * top_amount

        # Slight bottom indentation.
        bottom_mask = y < -0.48
        bottom_amount = np.clip(
            (-y[bottom_mask] - 0.48) / 0.24, 0.0, 1.0
        )
        v[bottom_mask, 1] += 0.045 * bottom_amount

        body.material = Material3D(
            diffuse_color=(32, 42, 190),
            ambient_coeff=0.28,
            diffuse_coeff=0.72,
            specular_coeff=0.30,
            shininess=24.0,
            double_sided=True,
        )
        body.compute_face_normals()
        root.add_child(ModelNode3D(name="body_node", mesh=body))

        # ---------------------------------------------------------------
        # Curved tapered stem.
        # ---------------------------------------------------------------
        stem_rings = 8
        stem_segments = 10
        stem_height = 0.27

        stem_vertices = []
        stem_faces = []

        for i in range(stem_rings):
            t = i / (stem_rings - 1)
            center_x = 0.035 * t + 0.025 * math.sin(t * math.pi)
            center_y = stem_height * t
            radius = 0.026 * (1.0 - 0.25 * t)

            for j in range(stem_segments):
                a = 2.0 * math.pi * j / stem_segments
                stem_vertices.append([
                    center_x + radius * math.cos(a),
                    center_y,
                    radius * math.sin(a),
                ])

        for i in range(stem_rings - 1):
            for j in range(stem_segments):
                a = i * stem_segments + j
                b = i * stem_segments + (j + 1) % stem_segments
                c = (i + 1) * stem_segments + (j + 1) % stem_segments
                d = (i + 1) * stem_segments + j
                stem_faces.append([a, b, c])
                stem_faces.append([a, c, d])

        stem = Mesh3D(
            vertices=np.asarray(stem_vertices, dtype=np.float32),
            faces=np.asarray(stem_faces, dtype=np.int32),
            material=Material3D(
                diffuse_color=(32, 75, 115),
                specular_coeff=0.12,
                shininess=10.0,
            ),
            name="curved_stem",
        )
        stem.compute_face_normals()

        stem_node = ModelNode3D(
            name="stem_node",
            mesh=stem,
            position=np.array([0.0, 0.57, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        )
        root.add_child(stem_node)

        # ---------------------------------------------------------------
        # Pointed green leaf.
        # ---------------------------------------------------------------
        leaf = create_uv_sphere(
            radius=1.0,
            lat_segs=12,
            lon_segs=20,
            color=(35, 145, 35),
            name="apple_leaf",
        )

        lv = leaf.vertices
        lx = lv[:, 0].copy()
        ly = lv[:, 1].copy()
        lz = lv[:, 2].copy()

        width_factor = np.sqrt(np.clip(1.0 - lx * lx, 0.0, 1.0))
        lv[:, 0] = lx * 0.23
        lv[:, 1] = ly * 0.018
        lv[:, 2] = lz * 0.105 * width_factor

        leaf.material = Material3D(
            diffuse_color=(35, 145, 35),
            specular_coeff=0.18,
            shininess=16.0,
            double_sided=True,
        )
        leaf.compute_face_normals()

        leaf_node = ModelNode3D(
            name="leaf_node",
            mesh=leaf,
            position=np.array([0.16, 0.79, 0.0], dtype=np.float32),
            rotation=np.array([
                math.radians(12),
                0.0,
                math.radians(28),
            ], dtype=np.float32),
            metadata={"skip_color_tint": True},
        )
        root.add_child(leaf_node)

        # Leaf central vein.
        vein = create_cylinder(
            radius_top=0.004,
            radius_bottom=0.006,
            height=0.32,
            segs=6,
            color=(45, 105, 25),
            name="leaf_midvein",
        )

        vein_node = ModelNode3D(
            name="leaf_vein_node",
            mesh=vein,
            position=np.array([0.16, 0.795, 0.0], dtype=np.float32),
            rotation=np.array([
                math.radians(12),
                0.0,
                math.radians(118),
            ], dtype=np.float32),
            scale=np.array([0.72, 1.0, 0.72], dtype=np.float32),
            metadata={"skip_color_tint": True},
        )
        root.add_child(vein_node)

        # Preserve existing rotation animation.
        def _anim(m: Model3D, t: float):
            root.rotation[1] = t * 0.5

        return Model3D(
            concept=concept,
            root=root,
            category="3D_OBJECT",
            animation_fn=_anim,
            description="Procedural 3D Red Apple with Lobed Body, Curved Stem and Leaf",
        )


    def _build_chair(self, concept: str) -> Model3D:
        root = ModelNode3D(name="chair_root")
        wood_color = (40, 90, 150)  # Warm wood BGR

        # Seat
        seat = create_box(width=1.0, height=0.1, depth=1.0, color=wood_color, name="seat")
        root.add_child(ModelNode3D(name="seat_node", mesh=seat, position=np.array([0.0, 0.0, 0.0], dtype=np.float32)))

        # 4 Legs
        leg_offsets = [(-0.4, -0.4), (0.4, -0.4), (-0.4, 0.4), (0.4, 0.4)]
        for idx, (lx, lz) in enumerate(leg_offsets):
            leg = create_cylinder(radius_top=0.045, radius_bottom=0.035, height=0.9, segs=8, color=wood_color, name=f"leg_{idx}")
            root.add_child(ModelNode3D(name=f"leg_node_{idx}", mesh=leg, position=np.array([lx, -0.45, lz], dtype=np.float32)))

        # Backrest (2 upright posts + 2 crossbars)
        for side, bx in [("left", -0.4), ("right", 0.4)]:
            post = create_cylinder(radius_top=0.04, radius_bottom=0.04, height=1.0, segs=8, color=wood_color, name=f"post_{side}")
            root.add_child(ModelNode3D(name=f"post_{side}", mesh=post, position=np.array([bx, 0.5, -0.45], dtype=np.float32)))

        rail1 = create_box(width=0.82, height=0.12, depth=0.06, color=wood_color, name="rail_top")
        root.add_child(ModelNode3D(name="rail1", mesh=rail1, position=np.array([0.0, 0.85, -0.45], dtype=np.float32)))
        rail2 = create_box(width=0.82, height=0.10, depth=0.06, color=wood_color, name="rail_mid")
        root.add_child(ModelNode3D(name="rail2", mesh=rail2, position=np.array([0.0, 0.5, -0.45], dtype=np.float32)))

        def _anim(m: Model3D, t: float):
            root.rotation[1] = t * 0.4
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description="Detailed 3D Wooden Dining Chair")

    def _build_car(self, concept: str) -> Model3D:
        root = ModelNode3D(name="car_root")
        body_col = (200, 50, 40)   # Blue
        wheel_col = (30, 30, 30)

        # Lower chassis
        chassis = create_box(width=1.8, height=0.35, depth=0.9, color=body_col, name="chassis")
        root.add_child(ModelNode3D(name="chassis_node", mesh=chassis, position=np.array([0.0, 0.0, 0.0], dtype=np.float32)))

        # Cabin / roof
        cabin = create_box(width=0.95, height=0.38, depth=0.8, color=(220, 180, 180), name="cabin")
        root.add_child(ModelNode3D(name="cabin_node", mesh=cabin, position=np.array([-0.1, 0.36, 0.0], dtype=np.float32)))

        # 4 Wheels
        wheel_nodes: List[ModelNode3D] = []
        for idx, (wx, wz) in enumerate([(-0.55, -0.48), (0.55, -0.48), (-0.55, 0.48), (0.55, 0.48)]):
            wheel = create_cylinder(radius_top=0.22, radius_bottom=0.22, height=0.14, segs=12, color=wheel_col, name=f"wheel_{idx}")
            w_node = ModelNode3D(name=f"w_{idx}", mesh=wheel, position=np.array([wx, -0.16, wz], dtype=np.float32), rotation=np.array([math.radians(90), 0.0, 0.0], dtype=np.float32))
            root.add_child(w_node)
            wheel_nodes.append(w_node)

        # Headlights
        for hx, hz in [(0.91, -0.28), (0.91, 0.28)]:
            hl = create_uv_sphere(radius=0.08, lat_segs=6, lon_segs=8, color=(50, 240, 255), name="headlight")
            root.add_child(ModelNode3D(name="hl", mesh=hl, position=np.array([hx, 0.05, hz], dtype=np.float32)))

        def _anim(m: Model3D, t: float):
            for w in wheel_nodes:
                w.rotation[1] = -t * 6.0
            root.rotation[1] = t * 0.4
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description="3D Vehicle with Rotating Wheels and Detailed Body")

    def _build_tree(self, concept: str) -> Model3D:
        root = ModelNode3D(name="tree_root")
        # Bark trunk
        trunk = create_cylinder(radius_top=0.12, radius_bottom=0.2, height=1.1, segs=10, color=(35, 75, 120), name="trunk")
        root.add_child(ModelNode3D(name="trunk_node", mesh=trunk, position=np.array([0.0, -0.35, 0.0], dtype=np.float32)))

        # 3 tiered volumetric foliage tiers
        tiers = [(0.75, 0.25, (40, 160, 40)), (0.60, 0.65, (50, 185, 50)), (0.42, 1.0, (60, 210, 60))]
        for idx, (rad, y_pos, col) in enumerate(tiers):
            canopy = create_uv_sphere(radius=rad, lat_segs=10, lon_segs=14, color=col, name=f"canopy_{idx}")
            canopy.vertices[:, 1] *= 0.7  # Flatten slightly
            canopy.compute_face_normals()
            root.add_child(ModelNode3D(name=f"c_{idx}", mesh=canopy, position=np.array([0.0, y_pos, 0.0], dtype=np.float32)))

        def _anim(m: Model3D, t: float):
            # Gentle wind sway
            root.rotation[2] = math.sin(t * 1.5) * 0.06
            root.rotation[1] = t * 0.3
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description="Volumetric 3D Foliage Tree")

    def _build_cup(self, concept: str) -> Model3D:
        root = ModelNode3D(name="cup_root")
        ceramic = (230, 230, 230)
        # Outer vessel
        vessel = create_cylinder(radius_top=0.45, radius_bottom=0.38, height=0.85, segs=14, color=ceramic, name="cup_body")
        root.add_child(ModelNode3D(name="vessel_node", mesh=vessel))

        # Handle (torus cut/offset)
        handle = create_torus(ring_radius=0.28, tube_radius=0.06, ring_segs=16, tube_segs=6, color=ceramic, name="handle")
        h_node = ModelNode3D(name="handle_node", mesh=handle, position=np.array([0.5, 0.0, 0.0], dtype=np.float32), rotation=np.array([0.0, 0.0, math.radians(90)], dtype=np.float32))
        root.add_child(h_node)

        def _anim(m: Model3D, t: float):
            root.rotation[1] = t * 0.6
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description="Ceramic 3D Mug with Handle")

    def _build_book(self, concept: str) -> Model3D:
        root = ModelNode3D(name="book_root")
        cover_col = (40, 40, 160)  # Red/maroon
        pages_col = (235, 235, 230)

        # Pages block
        pages = create_box(width=0.9, height=0.2, depth=1.2, color=pages_col, name="pages")
        root.add_child(ModelNode3D(name="pages_node", mesh=pages))

        # Top & bottom covers
        cover_top = create_box(width=0.94, height=0.025, depth=1.24, color=cover_col, name="cover_top")
        root.add_child(ModelNode3D(name="ct", mesh=cover_top, position=np.array([0.0, 0.11, 0.0], dtype=np.float32)))
        cover_bot = create_box(width=0.94, height=0.025, depth=1.24, color=cover_col, name="cover_bot")
        root.add_child(ModelNode3D(name="cb", mesh=cover_bot, position=np.array([0.0, -0.11, 0.0], dtype=np.float32)))

        # Spine
        spine = create_box(width=0.03, height=0.24, depth=1.24, color=cover_col, name="spine")
        root.add_child(ModelNode3D(name="spine_node", mesh=spine, position=np.array([-0.47, 0.0, 0.0], dtype=np.float32)))

        def _anim(m: Model3D, t: float):
            root.rotation[1] = t * 0.4
            root.rotation[0] = 0.3
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description="Bound 3D Book with Hardcover and Spine")

    def _build_dog(self, concept: str) -> Model3D:
        root = ModelNode3D(name="dog_root")
        fur_color = (60, 120, 180)  # Warm tan/golden brown (BGR)

        # Torso
        torso = create_cylinder(radius_top=0.32, radius_bottom=0.32, height=1.0, segs=10, color=fur_color, name="torso")
        root.add_child(ModelNode3D(name="torso_node", mesh=torso, rotation=np.array([0.0, 0.0, math.radians(90)], dtype=np.float32)))

        # Neck & Head
        neck = create_cylinder(radius_top=0.2, radius_bottom=0.24, height=0.45, segs=8, color=fur_color, name="neck")
        root.add_child(ModelNode3D(name="neck_node", mesh=neck, position=np.array([0.48, 0.28, 0.0], dtype=np.float32), rotation=np.array([0.0, 0.0, math.radians(-35)], dtype=np.float32)))

        head = create_uv_sphere(radius=0.26, lat_segs=8, lon_segs=10, color=fur_color, name="head")
        root.add_child(ModelNode3D(name="head_node", mesh=head, position=np.array([0.65, 0.52, 0.0], dtype=np.float32), metadata={"anim_role": "head"}))

        # Snout / muzzle
        snout = create_box(width=0.24, height=0.15, depth=0.18, color=(40, 90, 150), name="snout")
        root.add_child(ModelNode3D(name="snout_node", mesh=snout, position=np.array([0.84, 0.48, 0.0], dtype=np.float32)))

        # 4 Legs
        leg_positions = [(0.38, -0.45, -0.22), (0.38, -0.45, 0.22), (-0.38, -0.45, -0.22), (-0.38, -0.45, 0.22)]
        for i, (lx, ly, lz) in enumerate(leg_positions):
            leg = create_cylinder(radius_top=0.08, radius_bottom=0.06, height=0.55, segs=8, color=fur_color, name=f"leg_{i}")
            root.add_child(ModelNode3D(name=f"leg_{i}", mesh=leg, position=np.array([lx, ly, lz], dtype=np.float32)))

        # Wagging tail
        tail = create_cylinder(radius_top=0.03, radius_bottom=0.06, height=0.45, segs=6, color=fur_color, name="tail")
        tail_node = ModelNode3D(name="tail_node", mesh=tail, position=np.array([-0.52, 0.15, 0.0], dtype=np.float32), rotation=np.array([0.0, 0.0, math.radians(45)], dtype=np.float32), metadata={"anim_role": "tail"})
        root.add_child(tail_node)

        def _anim(m: Model3D, t: float):
            # Tail wagging animation
            tail_node.rotation[1] = math.sin(t * 8.0) * 0.45
            root.rotation[1] = t * 0.4
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description="Anatomical 3D Quadruped with Animated Wagging Tail")

    def _build_person(self, concept: str) -> Model3D:
        root = ModelNode3D(name="person_root")
        skin_col = (160, 190, 225)
        cloth_col = (180, 80, 50)

        # Torso
        torso = create_cylinder(radius_top=0.28, radius_bottom=0.24, height=0.75, segs=10, color=cloth_col, name="torso")
        root.add_child(ModelNode3D(name="torso_node", mesh=torso, position=np.array([0.0, 0.15, 0.0], dtype=np.float32)))

        # Head
        head = create_uv_sphere(radius=0.22, lat_segs=8, lon_segs=10, color=skin_col, name="head")
        root.add_child(ModelNode3D(name="head_node", mesh=head, position=np.array([0.0, 0.72, 0.0], dtype=np.float32)))

        # Arms
        arm_l = create_cylinder(radius_top=0.07, radius_bottom=0.05, height=0.6, segs=6, color=cloth_col, name="arm_l")
        root.add_child(ModelNode3D(name="arm_l_node", mesh=arm_l, position=np.array([-0.38, 0.15, 0.0], dtype=np.float32)))
        arm_r = create_cylinder(radius_top=0.07, radius_bottom=0.05, height=0.6, segs=6, color=cloth_col, name="arm_r")
        root.add_child(ModelNode3D(name="arm_r_node", mesh=arm_r, position=np.array([0.38, 0.15, 0.0], dtype=np.float32)))

        # Legs
        leg_l = create_cylinder(radius_top=0.09, radius_bottom=0.07, height=0.75, segs=8, color=(60, 60, 80), name="leg_l")
        root.add_child(ModelNode3D(name="leg_l_node", mesh=leg_l, position=np.array([-0.14, -0.55, 0.0], dtype=np.float32)))
        leg_r = create_cylinder(radius_top=0.09, radius_bottom=0.07, height=0.75, segs=8, color=(60, 60, 80), name="leg_r")
        root.add_child(ModelNode3D(name="leg_r_node", mesh=leg_r, position=np.array([0.14, -0.55, 0.0], dtype=np.float32)))

        def _anim(m: Model3D, t: float):
            root.rotation[1] = t * 0.4
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description="Articulated 3D Humanoid Figure")

    def _build_generic_fallback(self, concept: str) -> Model3D:
        """Generic useful 3D showcase representation (faceted gem pedestal with glowing concept core)."""
        root = ModelNode3D(name="fallback_root")
        # Octahedral multi-faceted prism
        gem = create_uv_sphere(radius=0.7, lat_segs=6, lon_segs=8, color=(240, 200, 50), name="gem_core")
        root.add_child(ModelNode3D(name="gem_node", mesh=gem))

        ring = create_torus(ring_radius=0.95, tube_radius=0.03, ring_segs=18, tube_segs=4, color=(0, 220, 240), name="ring")
        root.add_child(ModelNode3D(name="ring_node", mesh=ring, rotation=np.array([0.4, 0.0, 0.0], dtype=np.float32)))

        def _anim(m: Model3D, t: float):
            root.rotation[1] = t * 0.6
            root.rotation[0] = math.sin(t * 0.8) * 0.2
        return Model3D(concept=concept, root=root, category="3D_OBJECT", animation_fn=_anim, description=f"3D Representation for {concept}")

    @staticmethod
    def _spherical_band_mesh(
        radius: float,
        half_width: float,
        segs: int,
        axis: str,
        color: Tuple[int, int, int],
        name: str,
        metallic: float = 0.9,
        roughness: float = 0.28,
    ) -> Mesh3D:
        """Build a curvature-following engraved band hugging a sphere along a great circle."""
        verts = []
        faces = []
        r_outer = radius + 0.008
        for i in range(segs):
            phi = 2.0 * math.pi * i / segs
            cos_p, sin_p = math.cos(phi), math.sin(phi)
            for sign in (-1.0, 1.0):
                alpha = sign * half_width
                ca, sa = math.cos(alpha), math.sin(alpha)
                if axis == "y":
                    p = [r_outer * ca * cos_p, r_outer * sa, r_outer * ca * sin_p]
                elif axis == "x":
                    p = [r_outer * sa, r_outer * ca * cos_p, r_outer * ca * sin_p]
                else:
                    p = [r_outer * ca * cos_p, r_outer * ca * sin_p, r_outer * sa]
                verts.append(p)
        for i in range(segs):
            i_next = (i + 1) % segs
            a, b = 2 * i, 2 * i + 1
            c, d = 2 * i_next + 1, 2 * i_next
            faces.append([a, b, c])
            faces.append([a, c, d])
        mat = Material3D(
            diffuse_color=color,
            metallic=metallic,
            roughness=roughness,
            ambient_coeff=0.42,
            specular_coeff=0.55,
            shininess=48.0,
        )
        mesh = Mesh3D(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int32), material=mat, name=name)
        mesh.compute_face_normals()
        return mesh

    @staticmethod
    def _spherical_medallion_mesh(
        radius: float,
        normal_dir: Tuple[float, float, float],
        angular_radius: float,
        ring_width: float,
        segs: int,
        color: Tuple[int, int, int],
        name: str,
        metallic: float = 0.92,
        roughness: float = 0.2,
    ) -> Mesh3D:
        """Build a curved circular medallion ring conforming to the sphere surface."""
        n = np.array(normal_dir, dtype=np.float32)
        n = n / max(float(np.linalg.norm(n)), 1e-6)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(up, n)
        u = u / max(float(np.linalg.norm(u)), 1e-6)
        v = np.cross(n, u)

        r_surf = radius + 0.011
        verts = []
        faces = []
        for i in range(segs):
            phi = 2.0 * math.pi * i / segs
            tangent = math.cos(phi) * u + math.sin(phi) * v
            for ang in (max(0.02, angular_radius - ring_width), angular_radius):
                pt = r_surf * (math.cos(ang) * n + math.sin(ang) * tangent)
                verts.append(pt.tolist())
        for i in range(segs):
            i_next = (i + 1) % segs
            a, b = 2 * i, 2 * i + 1
            c, d = 2 * i_next + 1, 2 * i_next
            faces.append([a, b, c])
            faces.append([a, c, d])
        mat = Material3D(
            diffuse_color=color,
            metallic=metallic,
            roughness=roughness,
            ambient_coeff=0.45,
            specular_coeff=0.6,
            shininess=56.0,
        )
        mesh = Mesh3D(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int32), material=mat, name=name)
        mesh.compute_face_normals()
        return mesh

    def _build_steel_ball(self, concept: str) -> Model3D:
        """Construct Gyro Zeppeli's emerald-green engraved metallic Steel Ball."""
        root = ModelNode3D(name="steel_ball_root")
        radius = 0.58

        # 1. Emerald-green metallic sphere base
        body = create_uv_sphere(
            radius=radius,
            lat_segs=28,
            lon_segs=36,
            color=(55, 175, 35),
            name="steel_ball_body",
        )
        body.material.metallic = 0.85
        body.material.roughness = 0.22
        body.material.ambient_coeff = 0.45
        body.material.specular_coeff = 0.65
        body.material.shininess = 56.0
        root.add_child(ModelNode3D(name="steel_ball_body_node", mesh=body))

        # 2. Orthogonal great-circle engraved bands following the sphere curvature
        for axis, bname in (("y", "engraved_band_eq"), ("x", "engraved_band_mx"), ("z", "engraved_band_mz")):
            band = self._spherical_band_mesh(
                radius=radius,
                half_width=0.045,
                segs=48,
                axis=axis,
                color=(22, 90, 18),
                name=bname,
                metallic=0.9,
                roughness=0.34,
            )
            root.add_child(ModelNode3D(name=f"{bname}_node", mesh=band))

        # 3. Characteristic curved medallions on the sphere's 6 cardinal faces
        cardinals = (
            ("px", (1.0, 0.0, 0.0)),
            ("nx", (-1.0, 0.0, 0.0)),
            ("pz", (0.0, 0.0, 1.0)),
            ("nz", (0.0, 0.0, -1.0)),
            ("py", (0.0, 1.0, 0.0)),
            ("ny", (0.0, -1.0, 0.0)),
        )
        for tag, ndir in cardinals:
            outer = self._spherical_medallion_mesh(
                radius=radius,
                normal_dir=ndir,
                angular_radius=0.36,
                ring_width=0.075,
                segs=24,
                color=(85, 225, 120),
                name=f"engraved_medallion_outer_{tag}",
                metallic=0.92,
                roughness=0.18,
            )
            inner = self._spherical_medallion_mesh(
                radius=radius,
                normal_dir=ndir,
                angular_radius=0.19,
                ring_width=0.06,
                segs=20,
                color=(20, 80, 18),
                name=f"engraved_medallion_inner_{tag}",
                metallic=0.88,
                roughness=0.32,
            )
            root.add_child(ModelNode3D(name=f"medallion_outer_{tag}_node", mesh=outer))
            root.add_child(ModelNode3D(name=f"medallion_inner_{tag}_node", mesh=inner))

        # 4. Diagonal Spin-energy accent bands
        for idx, tilt in enumerate((math.radians(45.0), math.radians(-45.0))):
            accent = self._spherical_band_mesh(
                radius=radius + 0.002,
                half_width=0.022,
                segs=40,
                axis="y",
                color=(95, 235, 130),
                name=f"engraved_band_diag_{idx}",
                metallic=0.92,
                roughness=0.2,
            )
            root.add_child(ModelNode3D(
                name=f"engraved_band_diag_{idx}_node",
                mesh=accent,
                rotation=np.array([tilt, 0.0, tilt * 0.5], dtype=np.float32),
            ))

        def _anim(m: Model3D, t: float):
            root.rotation[1] = t * 1.0
            root.rotation[0] = 0.25 * math.sin(t * 1.2)

        return Model3D(
            concept=concept,
            root=root,
            category="3D_OBJECT",
            animation_fn=_anim,
            description="Gyro Zeppeli's Emerald-Green Engraved Metallic Steel Ball",
            metadata={"easter_egg": "jojo_steel_ball", "spin_accelerating": True},
        )

    def _build_electric_bulb(self, concept: str) -> Model3D:
        """Constructs an incandescent electric bulb with translucent dome, screw base, and filament."""
        root = ModelNode3D(name="electric_bulb_root")

        glass_col = (245, 232, 210)
        dome = create_uv_sphere(radius=0.44, lat_segs=18, lon_segs=24, color=glass_col, name="bulb_dome")
        dome.material = Material3D(
            diffuse_color=glass_col,
            opacity=0.42,
            roughness=0.14,
            specular_coeff=0.65,
            shininess=48.0,
            double_sided=True,
        )
        root.add_child(ModelNode3D(
            name="bulb_dome_node",
            mesh=dome,
            position=np.array([0.0, 0.24, 0.0], dtype=np.float32),
            metadata={"glow_role": "glass"},
        ))

        neck = create_cylinder(radius_top=0.30, radius_bottom=0.20, height=0.24, segs=18, color=glass_col, name="bulb_neck")
        neck.material = Material3D(
            diffuse_color=glass_col,
            opacity=0.42,
            roughness=0.14,
            specular_coeff=0.65,
            shininess=48.0,
            double_sided=True,
        )
        root.add_child(ModelNode3D(
            name="bulb_neck_node",
            mesh=neck,
            position=np.array([0.0, -0.14, 0.0], dtype=np.float32),
            metadata={"glow_role": "glass"},
        ))

        collar = create_cylinder(radius_top=0.21, radius_bottom=0.22, height=0.10, segs=18, color=(75, 165, 210), name="bulb_collar")
        collar.material.metallic = 0.75
        root.add_child(ModelNode3D(
            name="bulb_collar_node",
            mesh=collar,
            position=np.array([0.0, -0.30, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        screw = create_cylinder(radius_top=0.19, radius_bottom=0.17, height=0.28, segs=18, color=(200, 195, 185), name="bulb_screw")
        screw.material.metallic = 0.85
        root.add_child(ModelNode3D(
            name="bulb_screw_node",
            mesh=screw,
            position=np.array([0.0, -0.49, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        for idx, ry in enumerate((-0.40, -0.48, -0.56)):
            rib = create_torus(ring_radius=0.192, tube_radius=0.02, ring_segs=18, tube_segs=6, color=(190, 185, 175), name=f"bulb_rib_{idx}")
            rib.material.metallic = 0.85
            root.add_child(ModelNode3D(
                name=f"bulb_rib_node_{idx}",
                mesh=rib,
                position=np.array([0.0, ry, 0.0], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))

        insulator = create_cylinder(radius_top=0.14, radius_bottom=0.08, height=0.07, segs=12, color=(40, 45, 55), name="bulb_insulator")
        root.add_child(ModelNode3D(
            name="bulb_insulator_node",
            mesh=insulator,
            position=np.array([0.0, -0.66, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        contact = create_uv_sphere(radius=0.06, lat_segs=8, lon_segs=10, color=(75, 165, 210), name="bulb_contact")
        root.add_child(ModelNode3D(
            name="bulb_contact_node",
            mesh=contact,
            position=np.array([0.0, -0.71, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        stem = create_cylinder(radius_top=0.04, radius_bottom=0.06, height=0.34, segs=10, color=(205, 215, 225), name="bulb_stem")
        root.add_child(ModelNode3D(
            name="bulb_stem_node",
            mesh=stem,
            position=np.array([0.0, -0.02, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        for side, sx, rz in (("l", -0.085, 0.28), ("r", 0.085, -0.28)):
            lead = create_cylinder(radius_top=0.016, radius_bottom=0.016, height=0.34, segs=8, color=(120, 115, 110), name=f"bulb_lead_{side}")
            root.add_child(ModelNode3D(
                name=f"bulb_lead_{side}_node",
                mesh=lead,
                position=np.array([sx, 0.20, 0.0], dtype=np.float32),
                rotation=np.array([0.0, 0.0, rz], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))

        # Arched tungsten filament
        filament_bar = create_torus(ring_radius=0.13, tube_radius=0.018, ring_segs=18, tube_segs=6, color=(40, 165, 245), name="bulb_filament")
        filament_bar.material.ambient_coeff = 0.45
        root.add_child(ModelNode3D(
            name="bulb_filament_node",
            mesh=filament_bar,
            position=np.array([0.0, 0.34, 0.0], dtype=np.float32),
            rotation=np.array([math.radians(90), 0.0, 0.0], dtype=np.float32),
            metadata={"glow_role": "filament", "skip_color_tint": True},
        ))

        return Model3D(
            concept=concept,
            root=root,
            category="3D_OBJECT",
            description="Procedural 3D Electric Bulb with Translucent Dome, Screw Base, and Filament",
        )

    def _build_candle(self, concept: str) -> Model3D:
        """Constructs a wax candle with wick and extinguishable teardrop flame."""
        root = ModelNode3D(name="candle_root")

        wax = create_cylinder(radius_top=0.24, radius_bottom=0.26, height=0.90, segs=18, color=(205, 232, 245), name="candle_body")
        root.add_child(ModelNode3D(
            name="candle_body_node",
            mesh=wax,
            position=np.array([0.0, -0.10, 0.0], dtype=np.float32),
        ))

        rim = create_torus(ring_radius=0.22, tube_radius=0.032, ring_segs=18, tube_segs=6, color=(215, 240, 250), name="candle_rim")
        root.add_child(ModelNode3D(
            name="candle_rim_node",
            mesh=rim,
            position=np.array([0.0, 0.35, 0.0], dtype=np.float32),
        ))

        wick = create_cylinder(radius_top=0.014, radius_bottom=0.018, height=0.14, segs=8, color=(35, 35, 45), name="candle_wick")
        root.add_child(ModelNode3D(
            name="candle_wick_node",
            mesh=wick,
            position=np.array([0.0, 0.41, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        flame_pivot = ModelNode3D(
            name="candle_flame_p0",
            position=np.array([0.0, 0.56, 0.0], dtype=np.float32),
            metadata={"anim_role": "flame", "glow_role": "filament", "skip_color_tint": True},
        )
        outer_flame = create_uv_sphere(radius=0.085, lat_segs=10, lon_segs=12, color=(40, 175, 255), name="candle_flame_outer")
        outer_flame.vertices[:, 1] *= 1.85
        top_mask = outer_flame.vertices[:, 1] > 0.0
        outer_flame.vertices[top_mask, 0] *= 0.65
        outer_flame.vertices[top_mask, 2] *= 0.65
        outer_flame.compute_face_normals()
        flame_pivot.add_child(ModelNode3D(
            name="candle_flame_outer_node",
            mesh=outer_flame,
            metadata={"glow_role": "filament", "skip_color_tint": True},
        ))

        inner_flame = create_uv_sphere(radius=0.042, lat_segs=8, lon_segs=10, color=(160, 240, 255), name="candle_flame_inner")
        inner_flame.vertices[:, 1] *= 1.5
        inner_flame.compute_face_normals()
        flame_pivot.add_child(ModelNode3D(
            name="candle_flame_inner_node",
            mesh=inner_flame,
            position=np.array([0.0, -0.02, 0.0], dtype=np.float32),
            metadata={"glow_role": "filament", "skip_color_tint": True},
        ))
        root.add_child(flame_pivot)

        return Model3D(
            concept=concept,
            root=root,
            category="3D_OBJECT",
            description="Procedural 3D Wax Candle with Articulated Flame",
        )

    def _build_electric_motor(self, concept: str) -> Model3D:
        """Constructs an electric motor with stationary stator/jbox/LED and spinning rotor shaft."""
        root = ModelNode3D(name="electric_motor_root")

        stator = create_cylinder(radius_top=0.42, radius_bottom=0.42, height=0.84, segs=18, color=(180, 115, 55), name="stator_frame")
        stator.material.metallic = 0.55
        root.add_child(ModelNode3D(
            name="stator_node",
            mesh=stator,
            rotation=np.array([math.radians(90), 0.0, 0.0], dtype=np.float32),
        ))

        for idx, z_off in enumerate((-0.26, 0.0, 0.26)):
            fin = create_torus(ring_radius=0.43, tube_radius=0.025, ring_segs=20, tube_segs=6, color=(155, 95, 45), name=f"stator_fin_{idx}")
            root.add_child(ModelNode3D(
                name=f"stator_fin_node_{idx}",
                mesh=fin,
                position=np.array([0.0, 0.0, z_off], dtype=np.float32),
                rotation=np.array([math.radians(90), 0.0, 0.0], dtype=np.float32),
            ))

        for fx in (-0.30, 0.30):
            foot = create_box(width=0.14, height=0.10, depth=0.68, color=(80, 85, 95), name="motor_foot")
            root.add_child(ModelNode3D(
                name=f"motor_foot_{fx}",
                mesh=foot,
                position=np.array([fx, -0.44, 0.0], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))

        jbox = create_box(width=0.28, height=0.18, depth=0.28, color=(140, 90, 45), name="junction_box")
        root.add_child(ModelNode3D(
            name="jbox_node",
            mesh=jbox,
            position=np.array([0.0, 0.46, 0.0], dtype=np.float32),
        ))

        led = create_uv_sphere(radius=0.055, lat_segs=8, lon_segs=10, color=(45, 130, 45), name="motor_led")
        root.add_child(ModelNode3D(
            name="motor_led_node",
            mesh=led,
            position=np.array([0.0, 0.56, 0.09], dtype=np.float32),
            metadata={"glow_role": "indicator", "skip_color_tint": True},
        ))

        rotor_pivot = ModelNode3D(
            name="rotor_pivot",
            position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            metadata={"anim_role": "rotor", "spin_axis": "z"},
        )
        shaft = create_cylinder(radius_top=0.08, radius_bottom=0.08, height=1.38, segs=14, color=(205, 205, 215), name="rotor_shaft")
        shaft.material.metallic = 0.85
        rotor_pivot.add_child(ModelNode3D(
            name="shaft_node",
            mesh=shaft,
            rotation=np.array([math.radians(90), 0.0, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        pulley = create_cylinder(radius_top=0.19, radius_bottom=0.19, height=0.10, segs=14, color=(175, 180, 190), name="rotor_pulley")
        rotor_pivot.add_child(ModelNode3D(
            name="pulley_node",
            mesh=pulley,
            position=np.array([0.0, 0.0, 0.58], dtype=np.float32),
            rotation=np.array([math.radians(90), 0.0, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))
        for b_idx, angle in enumerate((0.0, math.pi * 0.5)):
            vane = create_box(width=0.44, height=0.06, depth=0.05, color=(65, 175, 235), name=f"rotor_vane_{b_idx}")
            rotor_pivot.add_child(ModelNode3D(
                name=f"rotor_vane_node_{b_idx}",
                mesh=vane,
                position=np.array([0.0, 0.0, 0.62], dtype=np.float32),
                rotation=np.array([0.0, 0.0, angle], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))
        root.add_child(rotor_pivot)

        return Model3D(
            concept=concept,
            root=root,
            category="TECHNICAL_ASSEMBLY",
            description="Procedural 3D Electric Motor with Stationary Stator and Articulated Rotor",
        )

    def _build_wind_turbine(self, concept: str) -> Model3D:
        """Constructs a wind turbine with stationary tower/nacelle and spinning 3-blade rotor."""
        root = ModelNode3D(name="wind_turbine_root")

        base_pad = create_cylinder(radius_top=0.35, radius_bottom=0.42, height=0.12, segs=16, color=(145, 150, 155), name="turbine_base")
        root.add_child(ModelNode3D(
            name="base_pad_node",
            mesh=base_pad,
            position=np.array([0.0, -1.20, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        tower = create_cylinder(radius_top=0.08, radius_bottom=0.14, height=2.40, segs=14, color=(235, 235, 238), name="tower_mast")
        root.add_child(ModelNode3D(name="tower_node", mesh=tower))

        nacelle = create_box(width=0.22, height=0.22, depth=0.55, color=(225, 228, 232), name="generator_nacelle")
        root.add_child(ModelNode3D(
            name="nacelle_node",
            mesh=nacelle,
            position=np.array([0.0, 1.25, 0.0], dtype=np.float32),
        ))

        rotor_pivot = ModelNode3D(
            name="rotor_pivot",
            position=np.array([0.0, 1.25, 0.35], dtype=np.float32),
            metadata={"anim_role": "rotor", "spin_axis": "z"},
        )
        hub = create_uv_sphere(radius=0.13, lat_segs=10, lon_segs=12, color=(210, 215, 220), name="rotor_hub")
        rotor_pivot.add_child(ModelNode3D(name="hub_node", mesh=hub, metadata={"skip_color_tint": True}))

        for idx in range(3):
            ang = idx * (2.0 * math.pi / 3.0)
            arm = ModelNode3D(
                name=f"blade_arm_{idx}",
                rotation=np.array([0.0, 0.0, ang], dtype=np.float32),
            )
            blade = create_box(width=0.09, height=1.08, depth=0.025, color=(242, 244, 248), name=f"blade_{idx}")
            arm.add_child(ModelNode3D(
                name=f"blade_{idx}_node",
                mesh=blade,
                position=np.array([0.0, 0.56, 0.0], dtype=np.float32),
            ))
            rotor_pivot.add_child(arm)
        root.add_child(rotor_pivot)

        return Model3D(
            concept=concept,
            root=root,
            category="TECHNICAL_ASSEMBLY",
            description="Procedural 3D Wind Turbine with Stationary Tower and Spinning Rotor Blades",
        )

    def _build_fan(self, concept: str) -> Model3D:
        """Constructs a desk fan with stationary guard cage and spinning 4-blade rotor."""
        root = ModelNode3D(name="fan_root")

        base = create_cylinder(radius_top=0.30, radius_bottom=0.33, height=0.08, segs=16, color=(75, 80, 95), name="fan_base")
        root.add_child(ModelNode3D(name="fan_base_node", mesh=base))

        neck = create_cylinder(radius_top=0.04, radius_bottom=0.048, height=0.68, segs=10, color=(155, 160, 170), name="fan_neck")
        root.add_child(ModelNode3D(
            name="fan_neck_node",
            mesh=neck,
            position=np.array([0.0, 0.36, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        cage = create_torus(ring_radius=0.49, tube_radius=0.03, ring_segs=24, tube_segs=6, color=(185, 190, 200), name="wire_cage_rim")
        root.add_child(ModelNode3D(
            name="fan_cage_node",
            mesh=cage,
            position=np.array([0.0, 0.80, 0.0], dtype=np.float32),
            rotation=np.array([math.radians(90), 0.0, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        rotor_pivot = ModelNode3D(
            name="rotor_pivot",
            position=np.array([0.0, 0.80, 0.0], dtype=np.float32),
            metadata={"anim_role": "rotor", "spin_axis": "z"},
        )
        hub = create_uv_sphere(radius=0.08, lat_segs=8, lon_segs=10, color=(95, 100, 115), name="fan_hub")
        rotor_pivot.add_child(ModelNode3D(name="fan_hub_node", mesh=hub, metadata={"skip_color_tint": True}))

        for idx in range(4):
            ang = idx * (math.pi * 0.5)
            arm = ModelNode3D(name=f"fan_blade_arm_{idx}", rotation=np.array([0.0, 0.0, ang], dtype=np.float32))
            blade = create_box(width=0.11, height=0.38, depth=0.02, color=(220, 180, 75), name=f"fan_blade_{idx}")
            arm.add_child(ModelNode3D(
                name=f"fan_blade_{idx}_node",
                mesh=blade,
                position=np.array([0.0, 0.22, 0.0], dtype=np.float32),
                rotation=np.array([0.0, 0.32, 0.0], dtype=np.float32),
            ))
            rotor_pivot.add_child(arm)
        root.add_child(rotor_pivot)

        return Model3D(
            concept=concept,
            root=root,
            category="3D_OBJECT",
            description="Procedural 3D Desk Fan with Protective Cage and Spinning Blades",
        )

    def _build_desk_lamp(self, concept: str) -> Model3D:
        """Constructs a desk lamp with base, stem, reflector shade, and inner warm bulb."""
        root = ModelNode3D(name="desk_lamp_root")

        base = create_cylinder(radius_top=0.33, radius_bottom=0.36, height=0.07, segs=18, color=(70, 75, 90), name="lamp_base")
        root.add_child(ModelNode3D(name="lamp_base_node", mesh=base))

        stem = create_cylinder(radius_top=0.026, radius_bottom=0.03, height=0.88, segs=10, color=(185, 190, 200), name="gooseneck_stem")
        root.add_child(ModelNode3D(
            name="lamp_stem_node",
            mesh=stem,
            position=np.array([0.0, 0.44, 0.0], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        shade = create_cylinder(radius_top=0.13, radius_bottom=0.32, height=0.36, segs=18, color=(190, 125, 60), name="lamp_shade")
        shade.material.double_sided = True
        shade_node = ModelNode3D(
            name="lamp_shade_node",
            mesh=shade,
            position=np.array([0.0, 0.92, 0.12], dtype=np.float32),
            rotation=np.array([0.40, 0.0, 0.0], dtype=np.float32),
            metadata={"glow_role": "glass"},
        )
        bulb = create_uv_sphere(radius=0.11, lat_segs=10, lon_segs=12, color=(175, 225, 245), name="lamp_bulb")
        shade_node.add_child(ModelNode3D(
            name="lamp_bulb_node",
            mesh=bulb,
            position=np.array([0.0, -0.06, 0.0], dtype=np.float32),
            metadata={"glow_role": "filament", "skip_color_tint": True},
        ))
        root.add_child(shade_node)

        return Model3D(
            concept=concept,
            root=root,
            category="3D_OBJECT",
            description="Procedural 3D Desk Lamp with Reflector Shade and Inner Bulb",
        )

    def _build_cat(self, concept: str) -> Model3D:
        """Constructs an articulated 3D cat with head, ears, eyes, paws, and wagging tail."""
        root = ModelNode3D(name="cat_root")
        fur_color = (55, 135, 220)   # Ginger orange (BGR)
        belly_color = (195, 235, 250)

        torso = create_uv_sphere(radius=0.32, lat_segs=14, lon_segs=18, color=fur_color, name="cat_torso")
        torso.vertices[:, 0] *= 0.88
        torso.vertices[:, 1] *= 0.82
        torso.vertices[:, 2] *= 1.45
        torso.compute_face_normals()
        root.add_child(ModelNode3D(name="cat_torso_node", mesh=torso, position=np.array([0.0, 0.02, -0.02], dtype=np.float32)))

        chest = create_uv_sphere(radius=0.20, lat_segs=10, lon_segs=12, color=belly_color, name="cat_chest")
        chest.vertices[:, 0] *= 0.85
        chest.vertices[:, 1] *= 0.90
        chest.vertices[:, 2] *= 0.70
        chest.compute_face_normals()
        root.add_child(ModelNode3D(
            name="cat_chest_node",
            mesh=chest,
            position=np.array([0.0, -0.02, 0.28], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        for idx, (lx, lz) in enumerate(((-0.17, 0.24), (0.17, 0.24), (-0.17, -0.26), (0.17, -0.26))):
            leg = create_cylinder(radius_top=0.072, radius_bottom=0.058, height=0.36, segs=10, color=fur_color, name=f"cat_leg_{idx}")
            root.add_child(ModelNode3D(name=f"cat_leg_{idx}_node", mesh=leg, position=np.array([lx, -0.24, lz], dtype=np.float32)))
            paw = create_uv_sphere(radius=0.068, lat_segs=8, lon_segs=10, color=belly_color, name=f"cat_paw_{idx}")
            paw.vertices[:, 1] *= 0.65
            paw.compute_face_normals()
            root.add_child(ModelNode3D(
                name=f"cat_paw_{idx}_node",
                mesh=paw,
                position=np.array([lx, -0.42, lz + 0.02], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))

        head_group = ModelNode3D(
            name="cat_head_p0",
            position=np.array([0.0, 0.25, 0.42], dtype=np.float32),
            metadata={"anim_role": "head"},
        )
        cranium = create_uv_sphere(radius=0.23, lat_segs=12, lon_segs=16, color=fur_color, name="cat_cranium")
        head_group.add_child(ModelNode3D(name="cat_cranium_node", mesh=cranium))

        snout = create_uv_sphere(radius=0.10, lat_segs=8, lon_segs=10, color=belly_color, name="cat_snout")
        head_group.add_child(ModelNode3D(
            name="cat_snout_node",
            mesh=snout,
            position=np.array([0.0, -0.05, 0.19], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        nose = create_uv_sphere(radius=0.036, lat_segs=6, lon_segs=8, color=(140, 80, 240), name="cat_nose")
        head_group.add_child(ModelNode3D(
            name="cat_nose_node",
            mesh=nose,
            position=np.array([0.0, -0.02, 0.28], dtype=np.float32),
            metadata={"skip_color_tint": True},
        ))

        for side, ex in (("l", -0.085), ("r", 0.085)):
            eye = create_uv_sphere(radius=0.034, lat_segs=6, lon_segs=8, color=(30, 30, 40), name=f"cat_eye_{side}")
            head_group.add_child(ModelNode3D(
                name=f"cat_eye_{side}_node",
                mesh=eye,
                position=np.array([ex, 0.05, 0.20], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))

        for side, ex, rz in (("l", -0.13, 0.22), ("r", 0.13, -0.22)):
            ear_node = ModelNode3D(
                name=f"ear_{side}_p0",
                position=np.array([ex, 0.19, 0.02], dtype=np.float32),
                rotation=np.array([0.0, 0.0, rz], dtype=np.float32),
                metadata={"anim_role": "ear"},
            )
            ear_outer = create_cylinder(radius_top=0.005, radius_bottom=0.075, height=0.17, segs=10, color=fur_color, name=f"ear_{side}_outer")
            ear_node.add_child(ModelNode3D(name=f"ear_{side}_outer_node", mesh=ear_outer))
            ear_inner = create_cylinder(radius_top=0.003, radius_bottom=0.042, height=0.11, segs=8, color=(175, 165, 250), name=f"ear_{side}_inner")
            ear_node.add_child(ModelNode3D(
                name=f"ear_{side}_inner_node",
                mesh=ear_inner,
                position=np.array([0.0, -0.01, 0.03], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))
            head_group.add_child(ear_node)
        root.add_child(head_group)

        tail_group = ModelNode3D(
            name="cat_tail_p0",
            position=np.array([0.0, 0.08, -0.44], dtype=np.float32),
            metadata={"anim_role": "tail"},
        )
        tail_seg1 = create_cylinder(radius_top=0.042, radius_bottom=0.048, height=0.26, segs=8, color=fur_color, name="cat_tail_seg1")
        tail_group.add_child(ModelNode3D(
            name="cat_tail_seg1_node",
            mesh=tail_seg1,
            position=np.array([0.0, 0.06, -0.10], dtype=np.float32),
            rotation=np.array([math.radians(-65), 0.0, 0.0], dtype=np.float32),
        ))
        tail_seg2 = create_cylinder(radius_top=0.032, radius_bottom=0.042, height=0.28, segs=8, color=fur_color, name="cat_tail_seg2")
        tail_group.add_child(ModelNode3D(
            name="cat_tail_seg2_node",
            mesh=tail_seg2,
            position=np.array([0.0, 0.24, -0.22], dtype=np.float32),
            rotation=np.array([math.radians(15), 0.0, 0.0], dtype=np.float32),
        ))
        root.add_child(tail_group)

        return Model3D(
            concept=concept,
            root=root,
            category="3D_OBJECT",
            description="Procedural Articulated 3D Cat with Head, Ears, and Wagging Tail",
        )

