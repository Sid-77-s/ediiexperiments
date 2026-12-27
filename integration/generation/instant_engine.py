"""
integration/generation/instant_engine.py — Instant, Zero-Cost, Local-First 3D Representation Engine.

Enforces:
1. Strict provider order: Active Visuals -> In-Memory Cache -> Local Library -> Procedural 3D -> Async Refinement.
2. Ultra-low latency: Immediate synchronous construction (< 50 ms cold, < 1 ms warm), zero neural stalls.
3. Zero-cost offline operation: Strictly forbids paid APIs, cloud services, and external subscriptions.
4. Persistent Visual ID across CREATE, MOVE, UPDATE, ANIMATE.
5. Version checks for stale asynchronous refinement task rejection.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
from integration.generation.asset_catalogue import LocalAssetPackResolver
from integration.generation.asset_retrieval import Local3DAssetRetriever
from integration.generation.geometry_primitives import create_box, create_cylinder, create_uv_sphere
from integration.generation.model3d import Material3D, Mesh3D, Model3D, ModelNode3D
import numpy as np
from integration.generation.models_ordinary import OrdinaryObject3DBuilder
from integration.generation.models_scientific import (
    build_atom_model,
    build_circuit_model,
    build_heart_model,
    build_mechanical_assembly_model,
    build_molecule_model,
    build_solar_system_model,
    build_wave_model,
)
from integration.generation.representation_planner import (
    FidelityLevel,
    RepresentationCategory,
    RepresentationPlanner,
    validate_concept,
)
from integration.generation.visual_quality import enhance_and_validate
from integration.multimodal_fusion.schemas import VisualPlan

logger = logging.getLogger(__name__)


class RepresentationUnavailableError(ValueError):
    """A concept has no verified exact asset or faithful local template."""

    def __init__(self, eligibility):
        self.eligibility = eligibility
        super().__init__(
            f"Representation unavailable for '{eligibility.concept}': "
            + "; ".join(eligibility.validation_reasons)
        )


class RepresentationQualityError(ValueError):
    """A verified identity did not meet its visual quality requirements."""

    def __init__(self, concept: str, result):
        self.result = result
        super().__init__(f"Visual quality rejected '{concept}': " + "; ".join(result.reasons))


def _clone_model_sharing_geometry(template: Model3D, concept: str, visual_id: str, version: int) -> Model3D:
    """Clones node hierarchy and materials while sharing immutable vertex/face numpy buffers zero-copy."""
    def _clone_node(src: ModelNode3D) -> ModelNode3D:
        cloned_mesh = None
        if src.mesh is not None:
            m = src.mesh
            mat = Material3D(
                diffuse_color=tuple(m.material.diffuse_color),
                ambient_coeff=m.material.ambient_coeff,
                diffuse_coeff=m.material.diffuse_coeff,
                specular_coeff=m.material.specular_coeff,
                shininess=m.material.shininess,
                roughness=m.material.roughness,
                metallic=m.material.metallic,
                opacity=m.material.opacity,
                wireframe=m.material.wireframe,
                double_sided=m.material.double_sided,
                emissive_color=tuple(getattr(m.material, "emissive_color", (0, 0, 0))),
                emissive_intensity=float(getattr(m.material, "emissive_intensity", 0.0)),
            )
            cloned_mesh = Mesh3D(
                vertices=m.vertices,
                faces=m.faces,
                normals=m.normals,
                colors=m.colors,
                material=mat,
                name=m.name,
            )
            if hasattr(m, "_prim_cache_v2"):
                setattr(cloned_mesh, "_prim_cache_v2", getattr(m, "_prim_cache_v2"))
        dst = ModelNode3D(
            name=src.name,
            mesh=cloned_mesh,
            position=src.position.copy(),
            rotation=src.rotation.copy(),
            scale=src.scale.copy(),
            visible=src.visible,
            metadata=dict(src.metadata),
        )
        for ch in src.children:
            dst.add_child(_clone_node(ch))
        return dst

    base_fn = template.animation_fn
    if getattr(base_fn, "_is_animation_engine_wrapper", False):
        base_fn = None

    return Model3D(
        concept=concept,
        root=_clone_node(template.root),
        visual_id=visual_id,
        version=version,
        animation_fn=base_fn,
        category=template.category,
        description=template.description,
        metadata=dict(template.metadata),
        animation_suspended=False,
    )


def _articulate_model_hierarchy(model: Model3D, concept_hint: str) -> None:
    """Enriches loaded GLB hierarchies with articulated pivots, glow roles, and skip_color_tint metadata."""
    clean = " ".join(str(concept_hint or model.concept or "").strip().lower().replace("_", " ").replace("-", " ").split())
    if not clean:
        return

    if any(k in clean for k in ("wind turbine", "windmill", "wind mill", "wind generator")):
        if model.find_node("rotor_pivot") is not None:
            return
        hub = model.find_node("hub")
        blades = [model.find_node(f"blade_{i}") for i in range(3)]
        if hub is not None and hub.parent is not None and any(b is not None for b in blades):
            container = hub.parent
            pivot_pos = np.array([0.0, 1.25, 0.35], dtype=np.float32)
            rotor_pivot = ModelNode3D(
                name="rotor_pivot",
                position=pivot_pos.copy(),
                metadata={"anim_role": "rotor", "spin_axis": "z"},
            )
            hub.metadata["skip_color_tint"] = True
            for part in [hub, *[b for b in blades if b is not None]]:
                if part.parent is container:
                    container.children.remove(part)
                    part.position = part.position - pivot_pos
                    rotor_pivot.add_child(part)
            container.add_child(rotor_pivot)
        return

    if any(k in clean for k in ("electric motor", "induction motor", "ac motor", "electromotor", "drive motor")) or clean == "motor":
        if model.find_node("rotor_pivot") is not None:
            return
        shaft = model.find_node("shaft")
        if shaft is not None and shaft.parent is not None:
            container = shaft.parent
            rotor_pivot = ModelNode3D(
                name="rotor_pivot",
                position=shaft.position.copy(),
                metadata={"anim_role": "rotor", "spin_axis": "x"},
            )
            container.children.remove(shaft)
            shaft.position = np.zeros(3, dtype=np.float32)
            shaft.metadata["skip_color_tint"] = True
            rotor_pivot.add_child(shaft)
            # Attach visible pulley/fan vanes onto shaft end so rotation is clearly visible
            pulley = create_cylinder(radius_top=0.18, radius_bottom=0.18, height=0.09, segs=12, color=(175, 180, 190), name="rotor_pulley")
            rotor_pivot.add_child(ModelNode3D(
                name="pulley_node",
                mesh=pulley,
                position=np.array([0.58, 0.0, 0.0], dtype=np.float32),
                rotation=np.array([0.0, 0.0, math.radians(90)], dtype=np.float32),
                metadata={"skip_color_tint": True},
            ))
            for idx, rx in enumerate((0.0, math.pi * 0.5)):
                vane = create_box(width=0.05, height=0.42, depth=0.06, color=(65, 175, 235), name=f"rotor_vane_{idx}")
                rotor_pivot.add_child(ModelNode3D(
                    name=f"rotor_vane_node_{idx}",
                    mesh=vane,
                    position=np.array([0.62, 0.0, 0.0], dtype=np.float32),
                    rotation=np.array([rx, 0.0, 0.0], dtype=np.float32),
                    metadata={"skip_color_tint": True},
                ))
            container.add_child(rotor_pivot)
            if model.find_node("motor_led_node") is None:
                led = create_uv_sphere(radius=0.055, lat_segs=8, lon_segs=10, color=(45, 130, 45), name="motor_led")
                container.add_child(ModelNode3D(
                    name="motor_led_node",
                    mesh=led,
                    position=np.array([0.0, 0.57, 0.09], dtype=np.float32),
                    metadata={"glow_role": "indicator", "skip_color_tint": True},
                ))
        return

    if any(k in clean for k in ("desk fan", "table fan", "electric fan", "cooling fan", "ceiling fan")) or clean == "fan":
        if model.find_node("rotor_pivot") is not None:
            return
        blade = model.find_node("blade")
        if blade is not None and blade.parent is not None:
            container = blade.parent
            rotor_pivot = ModelNode3D(
                name="rotor_pivot",
                position=blade.position.copy(),
                metadata={"anim_role": "rotor", "spin_axis": "x"},
            )
            container.children.remove(blade)
            blade.position = np.zeros(3, dtype=np.float32)
            rotor_pivot.add_child(blade)
            cross_blade = create_box(width=0.02, height=0.72, depth=0.14, color=(215, 175, 70), name="fan_cross_blade")
            rotor_pivot.add_child(ModelNode3D(
                name="fan_cross_blade_node",
                mesh=cross_blade,
                rotation=np.array([0.28, 0.0, 0.0], dtype=np.float32),
            ))
            hub = create_uv_sphere(radius=0.08, lat_segs=8, lon_segs=10, color=(95, 100, 115), name="fan_hub")
            rotor_pivot.add_child(ModelNode3D(name="fan_hub_node", mesh=hub, metadata={"skip_color_tint": True}))
            container.add_child(rotor_pivot)
            for static_name in ("neck", "cage"):
                st_node = model.find_node(static_name)
                if st_node is not None:
                    st_node.metadata["skip_color_tint"] = True
        return

    if any(k in clean for k in ("desk lamp", "table lamp", "reading lamp", "study light", "task light")) or clean == "lamp":
        shade = model.find_node("shade")
        if shade is not None and model.find_node("lamp_bulb_node") is None:
            shade.metadata["glow_role"] = "glass"
            stem = model.find_node("stem")
            if stem is not None:
                stem.metadata["skip_color_tint"] = True
            bulb = create_uv_sphere(radius=0.11, lat_segs=8, lon_segs=10, color=(175, 225, 245), name="lamp_bulb")
            shade.add_child(ModelNode3D(
                name="lamp_bulb_node",
                mesh=bulb,
                position=np.array([0.0, -0.05, 0.0], dtype=np.float32),
                metadata={"glow_role": "filament", "skip_color_tint": True},
            ))
        return

    if any(k in clean for k in ("cat", "kitty", "kitten", "feline")):
        head = model.find_node("head")
        if head is not None:
            head.metadata["anim_role"] = "head"
            for ear_name in ("ear_l", "ear_r"):
                ear = model.find_node(ear_name)
                if ear is not None:
                    ear.metadata["anim_role"] = "ear"
                    if ear.parent is head.parent and ear.parent is not None:
                        ear.parent.children.remove(ear)
                        ear.position = ear.position - head.position
                        head.add_child(ear)
        tail = model.find_node("tail")
        if tail is not None and model.find_node("cat_tail_pivot") is None and tail.parent is not None:
            container = tail.parent
            tail_pivot = ModelNode3D(
                name="cat_tail_pivot",
                position=np.array([0.0, 0.22, -0.52], dtype=np.float32),
                metadata={"anim_role": "tail"},
            )
            container.children.remove(tail)
            tail.position = tail.position - tail_pivot.position
            tail_pivot.add_child(tail)
            container.add_child(tail_pivot)
        return

    if any(k in clean for k in ("dog", "puppy", "hound", "canine")):
        head = model.find_node("head")
        if head is not None:
            head.metadata["anim_role"] = "head"
            snout = model.find_node("snout")
            if snout is not None and snout.parent is head.parent and snout.parent is not None:
                snout.parent.children.remove(snout)
                snout.position = snout.position - head.position
                head.add_child(snout)
        tail = model.find_node("tail")
        if tail is not None:
            tail.metadata["anim_role"] = "tail"


class InstantRepresentationEngine:
    """Instant local 3D representation engine providing immediate visual models."""

    def __init__(
        self,
        library_dir: Union[str, Path] = "assets/models",
        on_refinement_complete: Optional[Callable[[Model3D], None]] = None,
        asset_pack_dir: Optional[Union[str, Path]] = None,
        allowed_asset_licenses=None,
        allow_unknown_asset_licenses: bool = False,
        asset_retriever: Optional[Local3DAssetRetriever] = None,
        catalogue_db: Optional[Union[str, Path]] = None,
        synonyms: Optional[Dict[str, list[str]]] = None,
    ) -> None:
        self.library_dir = Path(library_dir)
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.ordinary_builder = OrdinaryObject3DBuilder(
            model_library_dir=self.library_dir,
            allowed_licenses=allowed_asset_licenses,
            allow_unknown_license=allow_unknown_asset_licenses,
        )
        self.asset_resolver = LocalAssetPackResolver(
            asset_pack_dir or self.library_dir,
            allowed_licenses=allowed_asset_licenses,
            allow_unknown_license=allow_unknown_asset_licenses,
        )
        if asset_retriever is not None:
            self.asset_retriever: Optional[Local3DAssetRetriever] = asset_retriever
        elif catalogue_db is not None:
            self.asset_retriever = Local3DAssetRetriever(
                database_path=catalogue_db,
                models_dir=asset_pack_dir or self.library_dir,
                allowed_licenses=allowed_asset_licenses,
                allow_unknown_license=allow_unknown_asset_licenses,
                synonyms=synonyms,
            )
        else:
            self.asset_retriever = None
        self.on_refinement_complete = on_refinement_complete
        self.animation_engine = AnimationEngine()

        self._lock = threading.RLock()
        self._cache: Dict[str, Model3D] = {}
        self._active_visuals: Dict[str, Model3D] = {}
        self._visual_versions: Dict[str, int] = {}

        self._refine_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="3DRefineWorker",
        )

    def normalize_key(self, concept: Optional[str]) -> Optional[str]:
        if not concept:
            return None
        cleaned = concept.strip().lower()
        if not cleaned or cleaned in ("—", "unknown", "none"):
            return None
        return cleaned

    def get_or_create_representation(
        self,
        concept: str,
        visual_id: Optional[str] = None,
        plan: Optional[VisualPlan] = None,
    ) -> Tuple[Model3D, float]:
        """
        Retrieves or constructs a 3D model instantly.
        Order: 1. _active_visuals -> 2. _cache -> 3. Local Curated GLB -> 4. Procedural 3D.
        """
        t0 = time.perf_counter()
        key = self.normalize_key(concept)
        if not key:
            raise ValueError(f"Invalid concept: '{concept}'")
        v_id = visual_id or f"vis_{key}"

        with self._lock:
            # 1. Existing Active Representation check FIRST (same visual_id persistence)
            if v_id in self._active_visuals:
                existing = self._active_visuals[v_id]
                if self.normalize_key(existing.concept) == key:
                    self.animation_engine.register(v_id, existing)
                    return existing, (time.perf_counter() - t0) * 1000.0

            # 2. Warm In-Memory Cache check SECOND (always clone so mutations never leak to cache)
            if key in self._cache:
                template = self._cache[key]
                version = self._visual_versions.get(v_id, 0) + 1
                self._visual_versions[v_id] = version
                model_hit = _clone_model_sharing_geometry(template, concept, v_id, version)
                self._active_visuals[v_id] = model_hit
                self.animation_engine.register(v_id, model_hit)
                return model_hit, (time.perf_counter() - t0) * 1000.0

        # 3. Validate concept & check local curated catalogue / GLB assets
        eligibility = validate_concept(concept)
        asset_required_concepts = {"planet.jupiter", "planet.earth", "atom.oxygen", "molecule.oxygen"}

        lookup_terms = [concept]
        if eligibility.identity is not None and eligibility.identity.canonical_id == "object.animal":
            lookup_terms.append(eligibility.identity.subtype)

        indexed_exact = None
        if self.asset_retriever is not None:
            for term in lookup_terms:
                try:
                    candidate = self.asset_retriever.resolve(term)
                    if candidate is not None and int(candidate[1].get("match_rank", 99)) <= 1:
                        indexed_exact = candidate
                        break
                except Exception:
                    indexed_exact = None
            if indexed_exact is not None and (
                not eligibility.available or eligibility.identity.canonical_id in asset_required_concepts
            ):
                from integration.generation.representation_planner import ConceptIdentity, RepresentationEligibility
                identity = ConceptIdentity(
                    "asset." + "_".join(key.split()),
                    "curated_asset",
                    key,
                    (key,),
                    ("exact catalogue name or alias match",),
                )
                eligibility = RepresentationEligibility(
                    concept, identity, FidelityLevel.EXACT, 0.95, ("matched exact catalogue metadata",), True
                )

        curated_exact = None
        if indexed_exact is None and self.asset_resolver is not None:
            for term in lookup_terms:
                try:
                    curated = self.asset_resolver.resolve(term)
                    if curated is not None:
                        curated_exact = curated
                        break
                except Exception:
                    curated_exact = None
            if curated_exact is not None and (
                not eligibility.available or eligibility.identity.canonical_id in asset_required_concepts
            ):
                from integration.generation.representation_planner import ConceptIdentity, RepresentationEligibility
                identity = ConceptIdentity(
                    "asset." + "_".join(key.split()),
                    "curated_asset",
                    key,
                    (key,),
                    ("curated asset metadata name or alias matches the requested concept",),
                )
                eligibility = RepresentationEligibility(
                    concept, identity, FidelityLevel.EXACT, 0.95, ("matched exact curated asset metadata",), True
                )

        if not eligibility.available:
            raise RepresentationUnavailableError(eligibility)

        canonical = eligibility.identity.canonical_id
        if indexed_exact is None and curated_exact is None and canonical in asset_required_concepts:
            raise RepresentationUnavailableError(
                type(eligibility)(
                    eligibility.concept,
                    eligibility.identity,
                    FidelityLevel.UNAVAILABLE,
                    0.0,
                    ("no exact single-entity template is available",),
                    False,
                )
            )

        if indexed_exact is not None or curated_exact is not None:
            model, _metadata = indexed_exact or curated_exact
            model.concept = concept
            _articulate_model_hierarchy(model, eligibility.identity.subtype or concept)
            self._apply_visual_quality(model, canonical, eligibility)
            with self._lock:
                model.visual_id = v_id
                model.version = self._visual_versions.get(v_id, 0) + 1
                model.metadata.update({
                    "canonical_concept_id": canonical,
                    "entity_type": eligibility.identity.entity_type,
                    "entity_subtype": eligibility.identity.subtype,
                    "aliases": list(eligibility.identity.aliases),
                    "required_features": list(eligibility.identity.distinguishing_features),
                    "representation_fidelity": eligibility.fidelity.value,
                    "representation_confidence": eligibility.confidence,
                    "validation_reasons": list(eligibility.validation_reasons),
                })
                self._visual_versions[v_id] = model.version
                self._cache[key] = _clone_model_sharing_geometry(model, concept, f"cache_{key}", 1)
                self._active_visuals[v_id] = model
                self.animation_engine.register(v_id, model)
            return model, (time.perf_counter() - t0) * 1000.0

        local_disk_asset = self.ordinary_builder.find_local_asset(key)
        if local_disk_asset is not None:
            local_disk_asset.concept = concept
            _articulate_model_hierarchy(local_disk_asset, eligibility.identity.subtype or concept)
            self._apply_visual_quality(local_disk_asset, canonical, eligibility)
            with self._lock:
                local_disk_asset.visual_id = v_id
                local_disk_asset.version = self._visual_versions.get(v_id, 0) + 1
                self._visual_versions[v_id] = local_disk_asset.version
                self._cache[key] = _clone_model_sharing_geometry(local_disk_asset, concept, f"cache_{key}", 1)
                self._active_visuals[v_id] = local_disk_asset
                self.animation_engine.register(v_id, local_disk_asset)
            return local_disk_asset, (time.perf_counter() - t0) * 1000.0

        # 4. Procedural 3D / Domain Template construction
        cat = RepresentationPlanner.select_category(concept, plan)
        model: Optional[Model3D] = None
        canonical_concept = eligibility.identity.subtype

        if cat in (RepresentationCategory.SCIENTIFIC_MODEL, RepresentationCategory.TECHNICAL_ASSEMBLY):
            model = self._build_scientific_or_technical(canonical_concept, canonical_concept)

        if model is None:
            model = self.ordinary_builder.build_or_retrieve(canonical_concept)

        model.concept = concept
        self._apply_visual_quality(model, canonical, eligibility)

        with self._lock:
            model.metadata.update({
                "canonical_concept_id": canonical,
                "entity_type": eligibility.identity.entity_type,
                "entity_subtype": eligibility.identity.subtype,
                "aliases": list(eligibility.identity.aliases),
                "required_features": list(eligibility.identity.distinguishing_features),
                "representation_fidelity": eligibility.fidelity.value,
                "representation_confidence": eligibility.confidence,
                "validation_reasons": list(eligibility.validation_reasons),
            })
            model.visual_id = v_id
            current_version = self._visual_versions.get(v_id, 0) + 1
            model.version = current_version
            self._visual_versions[v_id] = current_version
            self._cache[key] = _clone_model_sharing_geometry(model, concept, f"cache_{key}", 1)
            self._active_visuals[v_id] = model
            self.animation_engine.register(v_id, model)
            if canonical == "object.steel_ball":
                self.animation_engine.start(
                    v_id,
                    AnimationConfig(type=AnimationType.SPIN, axis="y", speed=1.0, accelerate=True),
                )

        latency = (time.perf_counter() - t0) * 1000.0
        logger.info("Constructed instant 3D model for '%s' [%s] in %.2f ms", key, cat.value, latency)

        try:
            self._refine_executor.submit(self._run_async_refinement, v_id, key, current_version)
        except RuntimeError:
            pass

        return model, latency

    @staticmethod
    def _apply_visual_quality(model: Model3D, canonical_id: str, eligibility=None) -> None:
        result = enhance_and_validate(model, canonical_id)
        if eligibility is not None and eligibility.identity is not None:
            model.metadata.update({
                "canonical_concept_id": eligibility.identity.canonical_id,
                "entity_type": eligibility.identity.entity_type,
                "entity_subtype": eligibility.identity.subtype,
                "aliases": list(eligibility.identity.aliases),
                "required_features": list(eligibility.identity.distinguishing_features),
                "representation_fidelity": eligibility.fidelity.value,
                "representation_confidence": eligibility.confidence,
                "validation_reasons": list(eligibility.validation_reasons),
            })
        model.metadata["visual_quality"] = {
            "passed": result.passed,
            "score": result.score,
            "reasons": list(result.reasons),
            "mesh_count": result.mesh_count,
            "triangle_count": result.triangle_count,
        }
        if not result.passed:
            raise RepresentationQualityError(model.concept, result)

    def _build_scientific_or_technical(self, concept: str, key: str) -> Optional[Model3D]:
        """Routes to domain-specific scientific and technical templates."""
        if any(w in key for w in ("motor", "turbine", "windmill")) and "gear" not in key:
            return None
        if any(w in key for w in ("atom", "bohr", "electron", "proton", "nucleus", "quantum")):
            return build_atom_model(concept)
        elif any(w in key for w in ("molecule", "water", "h2o", "co2", "methane", "ch4", "salt", "nacl", "chemical", "bond")):
            return build_molecule_model(concept)
        elif any(w in key for w in ("solar system", "planet", "sun", "orbit", "earth", "mars", "jupiter", "saturn")):
            return build_solar_system_model(concept)
        elif any(w in key for w in ("wave", "frequency", "sinusoid", "oscillation")):
            return build_wave_model(concept)
        elif any(w in key for w in ("heart", "cardiac")):
            return build_heart_model(concept)
        elif any(w in key for w in ("gear", "mechanical", "piston", "engine", "assembly")):
            return build_mechanical_assembly_model(concept)
        elif any(w in key for w in ("circuit", "resistor", "battery", "electrical")):
            return build_circuit_model(concept)
        return None

    def update_representation(self, visual_id: str, updates: dict) -> Optional[Model3D]:
        """Updates an existing active 3D representation in-place."""
        with self._lock:
            model = self._active_visuals.get(visual_id)
            if model is None:
                return None

            with model._lock:
                new_version = model.version + 1
                model.version = new_version
                self._visual_versions[visual_id] = new_version

                if "scale" in updates and updates["scale"] is not None:
                    s = float(updates["scale"])
                    model.root.scale[:] = [s, s, s]
                if "position" in updates and updates["position"] is not None:
                    pos = updates["position"]
                    pos_3 = [float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) >= 3 else 0.0]
                    model.root.position[:] = pos_3
                    model.metadata["screen_position"] = pos_3
                if "color" in updates and updates["color"] is not None:
                    tintable_meshes: list[Mesh3D] = []
                    all_meshes: list[Mesh3D] = []
                    stack = [(model.root, False)]
                    while stack:
                        node, parent_skipped = stack.pop()
                        if not node.visible:
                            continue
                        is_skipped = parent_skipped or bool(node.metadata.get("skip_color_tint"))
                        if node.mesh is not None:
                            all_meshes.append(node.mesh)
                            if not is_skipped:
                                tintable_meshes.append(node.mesh)
                        if node.children:
                            for ch in reversed(node.children):
                                stack.append((ch, is_skipped))
                    target_meshes = tintable_meshes if tintable_meshes else all_meshes
                    for mesh in target_meshes:
                        mesh.material.diffuse_color = updates["color"]
                        mesh.colors = None

            self.animation_engine.rebase(visual_id)
            return model

    def animate_representation(self, visual_id: str, config: AnimationConfig, request_id: Optional[str] = None) -> str:
        with self._lock:
            model = self._active_visuals.get(visual_id)
            if model is None:
                raise ValueError(f"No active representation for visual_id '{visual_id}'")
            self.animation_engine.register(visual_id, model)
            return self.animation_engine.start(visual_id, config, model_3d=model, request_id=request_id)

    def pause_animation(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        return self.animation_engine.pause(visual_id, track_id)

    def resume_animation(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        return self.animation_engine.resume(visual_id, track_id)

    def stop_animation(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        return self.animation_engine.stop(visual_id, track_id)

    def adjust_animation_speed(self, visual_id: str, factor: float) -> bool:
        return self.animation_engine.adjust_speed(visual_id, factor)

    def set_animation_diagnostic_sink(self, sink) -> None:
        self.animation_engine.set_diagnostic_sink(sink)

    def animation_compatibility(self, visual_id: str, config: AnimationConfig):
        return self.animation_engine.compatible(visual_id, config)

    def remove_representation(self, visual_id: str) -> None:
        """Removes a visual from active scene tracking."""
        with self._lock:
            self.animation_engine.unregister(visual_id)
            self._active_visuals.pop(visual_id, None)

    def _run_async_refinement(self, visual_id: str, key: str, task_version: int) -> None:
        """Background thread refining model materials and geometry without blocking main loop."""
        time.sleep(0.08)
        with self._lock:
            current_version = self._visual_versions.get(visual_id)
            if current_version != task_version:
                return
            model = self._active_visuals.get(visual_id)
            if model is None:
                return

        with model._lock:
            for mesh in model.get_meshes():
                mesh.material.specular_coeff = min(0.6, mesh.material.specular_coeff + 0.15)
                mesh.material.shininess = 32.0

        if self.on_refinement_complete:
            try:
                self.on_refinement_complete(model)
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            self.animation_engine.shutdown()
            self._refine_executor.shutdown(wait=False)
