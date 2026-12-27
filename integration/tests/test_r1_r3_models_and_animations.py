"""Black-box acceptance & regression tests for R1-R3 models, color updates,
power state (turn on / turn off), size preservation, and extended animations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
for _p in (
    str(_REPO),
    str(_REPO / "MagicMirror_Visualisation"),
    str(_REPO / "magic_mirror_nlp" / "nlp" / "sandbox"),
    str(_REPO / "magic_mirror_nlp" / "nlp"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from extraction.fast_processor import FastProcessor
from integration.adapters.asset_store import ConceptAssetStore
from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
from integration.generation.engine import GenerationEngine
from integration.generation.instant_engine import InstantRepresentationEngine
from integration.generation.model3d import Model3D, ModelNode3D
from integration.generation.renderer3d import SoftwareRenderer3D
from integration.generation.representation_planner import validate_concept
from integration.generation.schemas import GenerationRequest, JobState
from integration.multimodal_fusion.schemas import ActionType
from integration.runtime.multimodal_runtime import MultimodalRuntime
from integration.web.session import LiveMirrorSession
from integration_live_demo import LiveState
from utils.validator import NLPValidator


def _make_session_stack(tmp_path: Path):
    store = ConceptAssetStore(asset_dir=tmp_path)
    cat_db = _REPO / "assets" / "catalogue.db"
    pack_dir = _REPO / "assets" / "models"
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path,
        asset_pack_dir=pack_dir if pack_dir.is_dir() else None,
        catalogue_db=cat_db if cat_db.is_file() else None,
    )
    runtime = MultimodalRuntime()
    live = LiveState(generation_engine=gen)
    fp = FastProcessor()
    return store, gen, runtime, live, fp


def _step(fp: FastProcessor, runtime: MultimodalRuntime, live: LiveState, text: str):
    payload = fp.parse_command(text)
    assert payload is not None, f"FastProcessor returned None for {text!r}"
    valid, err = NLPValidator().validate_output(payload)
    assert valid, f"NLP schema violation for {text!r}: {err}"
    plan = runtime.process_nlp_update(json.dumps(payload))
    live.update_plan(plan)
    return payload, plan


def _collect_nodes(root: ModelNode3D) -> list[ModelNode3D]:
    nodes: list[ModelNode3D] = []
    stack = [root]
    while stack:
        n = stack.pop()
        nodes.append(n)
        stack.extend(reversed(n.children))
    return nodes


def _find_nodes_matching(model: Model3D, *keywords: str) -> list[ModelNode3D]:
    out: list[ModelNode3D] = []
    for n in _collect_nodes(model.root):
        low = n.name.lower()
        role = str(n.metadata.get("anim_role", "") or n.metadata.get("animRole", "")).lower()
        if role in keywords or any(k in low for k in keywords):
            out.append(n)
    return out


def _assert_finite_model(model: Model3D, t_samples=(0.0, 0.4, 1.1, 2.3)) -> None:
    for t in t_samples:
        meshes = model.get_all_meshes_with_transforms(t=t)
        assert len(meshes) > 0
        for mesh, mat in meshes:
            assert np.all(np.isfinite(mat)), f"Non-finite transform matrix at t={t} for {mesh.name}"
            assert np.all(np.isfinite(mesh.vertices)), f"Non-finite vertices at t={t} for {mesh.name}"
        for node in _collect_nodes(model.root):
            assert np.all(np.isfinite(node.position)), f"Non-finite node position on {node.name}"
            assert np.all(np.isfinite(node.rotation)), f"Non-finite node rotation on {node.name}"
            assert np.all(np.isfinite(node.scale)), f"Non-finite node scale on {node.name}"


# ---------------------------------------------------------------------------
# R2: Apple Creation & Color Updates (No Bogus Entity, Stem/Leaf Preservation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "color_phrase",
    [
        "change apple color to green",
        "change the apple's color to green",
        "change the color of apple to green",
        "change its color to green",
    ],
)
def test_r2_apple_color_phrases_update_existing_apple(tmp_path, color_phrase):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _, create_plan = _step(fp, runtime, live, "create a red apple")
        assert create_plan.action == ActionType.CREATE
        assert create_plan.concept == "apple"
        assert create_plan.visual_id == "apple"

        apple_model = store.get_asset("apple").model_3d
        assert apple_model is not None

        # Record initial non-body mesh colors (stem & leaf)
        initial_meshes = {m.name: tuple(m.material.diffuse_color) for m in apple_model.get_meshes()}
        assert "apple_body" in initial_meshes
        assert "curved_stem" in initial_meshes
        assert "apple_leaf" in initial_meshes
        orig_stem_color = initial_meshes["curved_stem"]

        # Color update must target existing "apple", never create "apple color"
        _, update_plan = _step(fp, runtime, live, color_phrase)
        assert update_plan.action == ActionType.UPDATE
        assert update_plan.visual_id == create_plan.visual_id
        assert update_plan.concept == "apple"
        assert "color:green" in update_plan.semantic_state.properties
        assert live.active_concept == "apple"
        assert not store.has_valid_asset("apple color")
        assert store.get_asset("apple color").model_3d is None

        updated_model = store.get_asset("apple").model_3d
        assert updated_model is apple_model
        updated_meshes = {m.name: tuple(m.material.diffuse_color) for m in updated_model.get_meshes()}

        # Apple body must now be predominantly green (BGR)
        b, g, r = updated_meshes["apple_body"]
        assert g > r and g > b, f"Expected green BGR for apple_body, got {(b, g, r)}"

        # Stem must retain its natural brown color instead of being painted body green
        assert updated_meshes["curved_stem"] == orig_stem_color
        assert updated_meshes["curved_stem"] != updated_meshes["apple_body"]
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


def test_r2_recreating_apple_does_not_leak_previous_color_from_cache(tmp_path):
    engine = InstantRepresentationEngine(library_dir=tmp_path)
    try:
        m1, _ = engine.get_or_create_representation("apple", visual_id="apple_v1")
        engine.update_representation("apple_v1", {"color": (35, 195, 45)})  # green BGR
        m1_body = next(m for m in m1.get_meshes() if m.name == "apple_body")
        assert m1_body.material.diffuse_color == (35, 195, 45)

        # Fresh visual_id must start with canonical red apple, not green cache leak
        m2, _ = engine.get_or_create_representation("apple", visual_id="apple_v2")
        assert m2 is not m1
        m2_body = next(m for m in m2.get_meshes() if m.name == "apple_body")
        b, g, r = m2_body.material.diffuse_color
        assert r > g and r > b, f"Fresh apple leaked previous color {(b, g, r)}"
    finally:
        engine.shutdown()


# ---------------------------------------------------------------------------
# R3: Power State (Turn On / Turn Off), Aliases, Articulation & Emissives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "create_concept,short_turn_off,expected_concept",
    [
        ("electric bulb", "turn off the bulb", "electric bulb"),
        ("electric motor", "turn off the motor", "electric motor"),
        ("desk lamp", "turn off the lamp", "desk lamp"),
        ("wind turbine", "turn off the windmill", "wind turbine"),
        ("fan", "turn off the ceiling fan", "fan"),
        ("candle", "turn off the candle", "candle"),
        ("cat", "turn off the cat", "cat"),
    ],
)
def test_r3_short_alias_turn_on_turn_off_and_color_lifecycle(
    tmp_path, create_concept, short_turn_off, expected_concept
):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _, create_plan = _step(fp, runtime, live, f"show me a {create_concept}")
        assert create_plan.action == ActionType.CREATE
        assert live.active_concept == expected_concept or expected_concept in (live.active_concept or "")
        vid = create_plan.visual_id

        # Color update works cleanly on R3 concept
        _, color_plan = _step(fp, runtime, live, "change its color to blue")
        assert color_plan.action == ActionType.UPDATE
        assert color_plan.visual_id == vid
        assert "color:blue" in color_plan.semantic_state.properties

        # Bare turn on
        _, on_plan = _step(fp, runtime, live, "turn on")
        assert on_plan.action == ActionType.ANIMATE
        assert on_plan.visual_id == vid
        assert on_plan.animation is not None
        assert on_plan.animation.type not in ("stop", "none")

        # Short alias turn off targets the active visual instead of spawning a duplicate
        _, off_plan = _step(fp, runtime, live, short_turn_off)
        assert off_plan.action == ActionType.ANIMATE
        assert off_plan.visual_id == vid
        assert off_plan.animation is not None
        assert off_plan.animation.type == "stop"

        model = store.get_asset(create_plan.concept).model_3d
        assert model is not None
        _assert_finite_model(model)
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


def test_r3_idle_turn_off_returns_none_and_does_not_create(tmp_path):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        for phrase in ("turn off", "turn off the bulb", "switch off the motor", "shut off the lamp"):
            payload = fp.parse_command(phrase)
            if payload is not None:
                plan = runtime.process_nlp_update(json.dumps(payload))
                assert plan.action == ActionType.NONE, f"Expected NONE when idle for {phrase!r}, got {plan.action}"
            assert fp.active_concept is None
            assert live.active_concept is None
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


def test_r3_oneshot_turn_on_named_object_creates_with_active_animation(tmp_path):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _, plan = _step(fp, runtime, live, "turn on the electric bulb")
        assert plan.action == ActionType.CREATE
        assert plan.animation is not None
        assert plan.animation.type not in ("stop", "none")

        model = store.get_asset(plan.concept).model_3d
        assert model is not None
        model.get_all_meshes_with_transforms(t=0.5)
        emissive_vals = [m.material.emissive_intensity for m in model.get_meshes()]
        assert max(emissive_vals) > 0.0, "One-shot 'turn on the electric bulb' must illuminate emissive materials"
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


@pytest.mark.parametrize("concept", ["electric motor", "wind turbine", "fan"])
def test_r3_rotary_models_spin_rotor_only_and_stop_freezes_pose(tmp_path, concept):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _, create_plan = _step(fp, runtime, live, f"show me a {concept}")
        assert create_plan.action == ActionType.CREATE
        model = store.get_asset(create_plan.concept).model_3d
        assert model is not None

        rotor_nodes = _find_nodes_matching(model, "rotor", "shaft", "blade", "fan_blade")
        assert len(rotor_nodes) >= 1, f"Expected rotor/blade node on {concept}"

        # Turn on -> rotor spins across t while root stays stationary
        _, on_plan = _step(fp, runtime, live, "turn on")
        assert on_plan.action == ActionType.ANIMATE

        model.get_all_meshes_with_transforms(t=0.1)
        rot_t1 = [n.rotation.copy() for n in rotor_nodes]
        root_rot_t1 = model.root.rotation.copy()

        model.get_all_meshes_with_transforms(t=1.3)
        rot_t2 = [n.rotation.copy() for n in rotor_nodes]
        root_rot_t2 = model.root.rotation.copy()

        assert any(not np.allclose(a, b) for a, b in zip(rot_t1, rot_t2)), (
            f"Expected rotor articulation on {concept} when turned on"
        )
        assert np.allclose(root_rot_t1, root_rot_t2), (
            f"Expected housing/tower of {concept} to stay stationary under operate"
        )

        # Turn off -> rotor stops and returns to base pose
        _, off_plan = _step(fp, runtime, live, "turn off")
        assert off_plan.animation.type == "stop"

        model.get_all_meshes_with_transforms(t=0.4)
        off_t1 = [n.rotation.copy() for n in rotor_nodes]
        model.get_all_meshes_with_transforms(t=1.8)
        off_t2 = [n.rotation.copy() for n in rotor_nodes]
        for a, b in zip(off_t1, off_t2):
            assert np.allclose(a, b)
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


@pytest.mark.parametrize("concept", ["electric bulb", "desk lamp", "candle"])
def test_r3_light_models_glow_on_turn_on_and_extinguish_on_turn_off(tmp_path, concept):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _, create_plan = _step(fp, runtime, live, f"show me a {concept}")
        model = store.get_asset(create_plan.concept).model_3d
        assert model is not None

        _step(fp, runtime, live, "turn on")
        model.get_all_meshes_with_transforms(t=0.6)
        emissives_on = [m.material.emissive_intensity for m in model.get_meshes()]
        assert max(emissives_on) > 0.0, f"Expected positive emissive intensity for {concept} when turned on"

        renderer = SoftwareRenderer3D()
        canvas_on = np.zeros((240, 240, 3), dtype=np.uint8)
        assert renderer.render(canvas_on, model, bbox=(0.1, 0.1, 0.9, 0.9), t=0.6)
        assert np.any(canvas_on > 0)

        if concept == "candle":
            flame_nodes = _find_nodes_matching(model, "flame")
            assert len(flame_nodes) >= 1
            assert any(n.visible for n in flame_nodes)

        _step(fp, runtime, live, "turn off")
        model.get_all_meshes_with_transforms(t=1.2)
        emissives_off = [m.material.emissive_intensity for m in model.get_meshes(include_hidden=True)]
        assert max(emissives_off) == pytest.approx(0.0, abs=1e-4)

        if concept == "candle":
            flame_nodes = _find_nodes_matching(model, "flame")
            assert all(
                not n.visible
                for n in flame_nodes
                if n.metadata.get("anim_role") == "flame"
            )
            assert not any("flame" in m.name for m in model.get_meshes(include_hidden=False))
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


def test_r3_cat_play_articulation_and_idempotent_stop_halts_turntable(tmp_path):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _, create_plan = _step(fp, runtime, live, "show me a cat")
        model = store.get_asset(create_plan.concept).model_3d
        assert model is not None

        # Turn off immediately after CREATE (when no track was active) must freeze turntable spin!
        _, immediate_off = _step(fp, runtime, live, "turn off")
        assert immediate_off.animation.type == "stop"

        renderer = SoftwareRenderer3D()
        frame_a = np.zeros((200, 200, 3), dtype=np.uint8)
        frame_b = np.zeros((200, 200, 3), dtype=np.uint8)
        assert renderer.render(frame_a, model, bbox=(0.1, 0.1, 0.9, 0.9), t=0.0)
        assert renderer.render(frame_b, model, bbox=(0.1, 0.1, 0.9, 0.9), t=1.6)
        assert np.array_equal(frame_a, frame_b), "Immediate stop/turn off must halt default turntable rotation"

        # Turn on -> cat plays (tail/head/ears articulate)
        _, on_plan = _step(fp, runtime, live, "turn on")
        assert on_plan.action == ActionType.ANIMATE

        articulated = _find_nodes_matching(model, "tail", "head", "ear")
        assert len(articulated) >= 2

        model.get_all_meshes_with_transforms(t=0.2)
        pose_1 = [n.rotation.copy() for n in articulated]
        model.get_all_meshes_with_transforms(t=1.1)
        pose_2 = [n.rotation.copy() for n in articulated]
        assert any(not np.allclose(a, b) for a, b in zip(pose_1, pose_2))

        # Turn off -> restores base poses
        _step(fp, runtime, live, "turn off")
        model.get_all_meshes_with_transforms(t=0.5)
        stopped_1 = [n.rotation.copy() for n in articulated]
        model.get_all_meshes_with_transforms(t=1.5)
        stopped_2 = [n.rotation.copy() for n in articulated]
        for a, b in zip(stopped_1, stopped_2):
            assert np.allclose(a, b)
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


# ---------------------------------------------------------------------------
# Size Changes & Scale Preservation Across Follow-Ups
# ---------------------------------------------------------------------------


def test_size_changes_and_scale_preservation_across_color_update(tmp_path):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        # Idle size change must not create an entity
        for idle_size in ("make it bigger", "make it smaller"):
            payload = fp.parse_command(idle_size)
            if payload is not None:
                plan = runtime.process_nlp_update(json.dumps(payload))
                assert plan.action == ActionType.NONE

        _step(fp, runtime, live, "create a red apple")
        _, big_plan = _step(fp, runtime, live, "make it bigger")
        assert big_plan.action == ActionType.UPDATE
        assert big_plan.spatial is not None and big_plan.spatial.scale is not None
        bigger_scale = big_plan.spatial.scale
        assert bigger_scale > 1.0

        # Subsequent color change MUST preserve bigger_scale
        _, color_plan = _step(fp, runtime, live, "change its color to green")
        assert color_plan.action == ActionType.UPDATE
        assert color_plan.spatial is not None
        assert color_plan.spatial.scale == pytest.approx(bigger_scale, abs=1e-4)

        model = store.get_asset("apple").model_3d
        assert model is not None
        assert model.root.scale[0] == pytest.approx(bigger_scale, abs=1e-4)

        # Make it smaller reduces scale
        _, small_plan = _step(fp, runtime, live, "make it smaller")
        assert small_plan.action == ActionType.UPDATE
        assert small_plan.spatial is not None and small_plan.spatial.scale is not None
        assert small_plan.spatial.scale < bigger_scale
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


# ---------------------------------------------------------------------------
# Extended Animations & Existing Regression Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase,expected_anim",
    [
        ("make it glow", "glow"),
        ("make it float", "float"),
        ("make it jump", "jump"),
        ("make it wobble", "wobble"),
        ("make it breathe", "breathe"),
        ("make it play", "play"),
    ],
)
def test_extended_animations_parse_execute_and_render_finitely(tmp_path, phrase, expected_anim):
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _step(fp, runtime, live, "show me a cat")
        _, anim_plan = _step(fp, runtime, live, phrase)
        assert anim_plan.action == ActionType.ANIMATE
        assert anim_plan.animation is not None
        assert anim_plan.animation.type == expected_anim

        model = store.get_asset("cat").model_3d
        assert model is not None
        _assert_finite_model(model)

        renderer = SoftwareRenderer3D()
        canvas = np.zeros((200, 200, 3), dtype=np.uint8)
        assert renderer.render(canvas, model, bbox=(0.1, 0.1, 0.9, 0.9), t=0.75)
        assert np.any(canvas > 0)
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


def test_existing_concept_and_idle_regression_guards():
    assert validate_concept("planet").available is False
    assert validate_concept("oxygen atom").available is False
    assert validate_concept("oxygen molecule").available is False
    assert validate_concept("red sphere").identity is None
    assert validate_concept("apple").identity.aliases == ("apple",)

    fp = FastProcessor()
    for idle_cmd in ("Okay, pause the animation.", "Pause.", "Test", "Make it go fast", "I saw a dog yesterday"):
        res = fp.parse_command(idle_cmd)
        if res is not None:
            plan = MultimodalRuntime().process_nlp_update(json.dumps(res))
            assert plan.action == ActionType.NONE


# ---------------------------------------------------------------------------
# Gate 1 & Gate 2 Permanent Regression Tests
# ---------------------------------------------------------------------------


def test_regression_word_boundary_display_does_not_trigger_play_animate(tmp_path):
    """'play' inside 'display' must not hijack duplicate/color 'display ...' into ANIMATE."""
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        _, p1 = _step(fp, runtime, live, "display dog")
        _, p2 = _step(fp, runtime, live, "display dog")
        assert p1.action == ActionType.CREATE
        assert p2.action == ActionType.UPDATE
        assert p2.visual_id == p1.visual_id

        _, p_apple = _step(fp, runtime, live, "display apple")
        _, p_red = _step(fp, runtime, live, "display red apple")
        assert p_apple.action == ActionType.CREATE
        assert p_red.action == ActionType.UPDATE
        assert p_red.visual_id == p_apple.visual_id
        assert "color:red" in p_red.semantic_state.properties
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()


def test_regression_session_bare_animation_verbs_noop_when_idle_and_active(tmp_path):
    """Bare 'spin'/'glow' must emit ignored_noop/NONE and never create bogus visuals or wipe active state."""
    store = ConceptAssetStore(asset_dir=tmp_path)
    cat_db = _REPO / "assets" / "catalogue.db"
    pack_dir = _REPO / "assets" / "models"
    gen = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path,
        asset_pack_dir=pack_dir if pack_dir.is_dir() else None,
        catalogue_db=cat_db if cat_db.is_file() else None,
    )
    session = LiveMirrorSession(
        auto_start_hardware=False,
        asset_store=store,
        generation_engine=gen,
    )
    session.start()
    try:
        # 1. Idle bare animation verbs
        for bare in ("spin", "glow"):
            status = session._route_command_text(bare, source="ui", timestamp=100.0)
            assert status == "ignored_noop", f"Expected ignored_noop for idle {bare!r}, got {status!r}"
            snap = session.get_state_snapshot()
            assert snap["plan"]["action"] == "NONE"
            assert session.live_state.active_visual_id is None
            assert session.live_state.active_concept is None
            assert not store.has_valid_asset(bare)

        # 2. Active 'motor' must remain intact on bare 'spin'/'glow'
        created = session.submit_command("show me a motor")
        assert created["plan"]["action"] == "CREATE"
        active_vid = session.live_state.active_visual_id
        active_concept = session.live_state.active_concept
        assert active_vid is not None and active_concept is not None

        for bare in ("spin", "glow"):
            status = session._route_command_text(bare, source="ui", timestamp=101.0)
            assert status == "ignored_noop", f"Expected ignored_noop for active {bare!r}, got {status!r}"
            snap = session.get_state_snapshot()
            assert snap["plan"]["action"] == "NONE"
            assert session.live_state.active_visual_id == active_vid
            assert session.live_state.active_concept == active_concept
            assert not store.has_valid_asset(bare)
    finally:
        session.stop()


def test_regression_named_speed_modifiers_and_deictic_rotate_faster(tmp_path):
    """Named speed modifiers ('make the windmill faster') and 'Make it rotate faster' parity."""
    store, gen, runtime, live, fp = _make_session_stack(tmp_path)
    try:
        # Idle guards
        assert fp.parse_command("Make it rotate faster") is None
        for idle_phrase in ("make the windmill faster", "make the wind turbine slower"):
            payload = fp.parse_command(idle_phrase)
            if payload is not None:
                plan = runtime.process_nlp_update(json.dumps(payload))
                assert plan.action == ActionType.NONE, f"Expected NONE when idle for {idle_phrase!r}"

        # Active wind turbine
        _, create_plan = _step(fp, runtime, live, "show me a wind turbine")
        assert create_plan.action == ActionType.CREATE
        vid = create_plan.visual_id

        _, fast_plan = _step(fp, runtime, live, "make the windmill faster")
        assert fast_plan.action == ActionType.ANIMATE
        assert fast_plan.visual_id == vid
        assert fast_plan.animation is not None
        assert fast_plan.animation.type == "speed_up"

        _, slow_plan = _step(fp, runtime, live, "make the wind turbine slower")
        assert slow_plan.action == ActionType.ANIMATE
        assert slow_plan.visual_id == vid
        assert slow_plan.animation is not None
        assert slow_plan.animation.type == "speed_down"

        _, rot_fast = _step(fp, runtime, live, "Make it rotate faster")
        assert rot_fast.action == ActionType.ANIMATE
        assert rot_fast.visual_id == vid
        assert rot_fast.animation is not None
        assert rot_fast.animation.type == "rotate"
        assert rot_fast.animation.speed > 1.0
    finally:
        gen.shutdown(wait=True)
        gen.instant_engine.shutdown()
