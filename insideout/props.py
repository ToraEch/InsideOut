# SPDX-License-Identifier: GPL-3.0-or-later
"""Properties stored on a character's armature object (``obj.insideout``)."""
import bpy

from .core import catalogue, measure

_pending: dict = {}      # rig name -> due time for the rig refit
_shape_dirty: set = set()


def _owner_rig(item):
    """The armature object that owns a SliderParam / InsideOutCharacter."""
    return item.id_data


def _schedule(rig):
    """Reshape now (cheap, ~25 ms) and refit the skeleton after a short pause."""
    from .base import builder
    from . import prefs
    p = prefs.get()
    live = p.live_update if p else True
    if bpy.app.background or not live:
        if bpy.app.background:
            builder.apply_shape(rig, refit_rig=False)
        else:
            _shape_dirty.add(rig.name)
            _ensure_timer()
        return
    builder.apply_shape(rig, refit_rig=False)
    delay = p.rig_refit_delay if p else 0.6
    import time
    _pending[rig.name] = time.monotonic() + delay
    _ensure_timer()


def _timer():
    import time
    from .base import builder
    now = time.monotonic()
    for name in list(_shape_dirty):
        rig = bpy.data.objects.get(name)
        _shape_dirty.discard(name)
        if rig is not None:
            builder.apply_shape(rig, refit_rig=False)
            _pending[name] = now
    for name, due in list(_pending.items()):
        if due <= now:
            _pending.pop(name, None)
            rig = bpy.data.objects.get(name)
            if rig is not None and rig.mode == 'OBJECT' and bpy.context.mode == 'OBJECT':
                try:
                    builder.refit_rig(rig)
                except RuntimeError:
                    _pending[name] = now + 0.5
    return 0.1 if (_pending or _shape_dirty) else None


def _ensure_timer():
    if not bpy.app.timers.is_registered(_timer):
        bpy.app.timers.register(_timer, first_interval=0.05)


_mirroring = False


def _on_param(self, context):
    global _mirroring
    rig = _owner_rig(self)
    char = rig.insideout
    if char.mute_updates:
        return
    if char.symmetric and not _mirroring and self.kind == 'LOCAL' and self.name[:2] in ("l-", "r-"):
        other = ("r-" if self.name.startswith("l-") else "l-") + self.name[2:]
        it = char.params.get(other)
        if it is not None and abs(it.bi - self.bi) > 1e-9:
            _mirroring = True
            try:
                it.bi = self.bi
            finally:
                _mirroring = False
    _schedule(rig)


def _get_pct_uni(self):
    return self.uni * 100.0


def _set_pct_uni(self, value):
    self.uni = min(1.0, max(0.0, value / 100.0))


def _get_pct_bi(self):
    return self.bi * 100.0


def _set_pct_bi(self, value):
    self.bi = min(1.0, max(-1.0, value / 100.0))


class SliderParam(bpy.types.PropertyGroup):
    """One Anny parameter. ``name`` is the Anny label."""
    kind: bpy.props.EnumProperty(items=[('PHENOTYPE', "Phenotype", ""), ('LOCAL', "Local", "")])
    uni: bpy.props.FloatProperty(name="Value", min=0.0, max=1.0, default=0.5, update=_on_param,
                                 subtype='FACTOR', precision=3)
    bi: bpy.props.FloatProperty(name="Value", soft_min=-1.0, soft_max=1.0, min=-1.0, max=1.0, default=0.0,
                                update=_on_param, precision=3)
    pct_uni: bpy.props.FloatProperty(name="Value", get=_get_pct_uni, set=_set_pct_uni, subtype='PERCENTAGE',
                                     min=0.0, max=100.0, precision=0, description="Slider value in percent")
    # subtype NONE on purpose: Blender draws PERCENTAGE as a bar filled from the left,
    # which makes the neutral 0 look half full
    pct_bi: bpy.props.FloatProperty(name="Value", get=_get_pct_bi, set=_set_pct_bi, subtype='NONE',
                                    min=-100.0, max=100.0, soft_min=-100.0, soft_max=100.0, step=100, precision=0,
                                    description="-100 to +100 percent; 0 is the base shape")
    locked: bpy.props.BoolProperty(name="Lock", description="Keep this value when randomising", default=False)


def _get_age_years(self):
    it = self.params.get("age")
    return measure.age_years(it.uni) if it else 25.0


def _set_age_years(self, value):
    it = self.params.get("age")
    if it:
        it.uni = measure.age_value(value)


def _on_tab(self, context):
    """Frame the head on the Face tab and the whole body elsewhere."""
    from . import prefs
    p = prefs.get()
    if bpy.app.background or (p is not None and not p.auto_frame):
        return
    screen = getattr(context, "screen", None)
    if screen is None:
        return
    from .ui import workspace
    workspace.frame(screen, self.id_data, "FACE" if self.tab == "FACE" else "BODY")


def _tab_items(self, context):
    return [(t[0], t[1], f"{t[1]} sliders", t[2], i) for i, t in enumerate(catalogue.TABS)]


def _on_symmetric(self, context):
    if self.symmetric:  # merge: make right side follow left
        self.mute_updates = True
        try:
            for it in self.params:
                if it.name.startswith("l-"):
                    r = self.params.get("r-" + it.name[2:])
                    if r is not None:
                        avg = 0.5 * (it.bi + r.bi)
                        it.bi = avg
                        r.bi = avg
        finally:
            self.mute_updates = False
        _schedule(self.id_data)


class InsideOutCharacter(bpy.types.PropertyGroup):
    is_character: bpy.props.BoolProperty(default=False)
    params: bpy.props.CollectionProperty(type=SliderParam)
    body: bpy.props.PointerProperty(type=bpy.types.Object)
    tab: bpy.props.EnumProperty(name="Tab", items=_tab_items, update=_on_tab)
    search: bpy.props.StringProperty(name="Search", description="Filter sliders by name (all tabs)",
                                     options={'TEXTEDIT_UPDATE', 'SKIP_SAVE'})
    symmetric: bpy.props.BoolProperty(name="Symmetry", default=True, update=_on_symmetric,
                                      description="Left and right sides move together")
    mute_updates: bpy.props.BoolProperty(default=False, options={'SKIP_SAVE'})
    rig_dirty: bpy.props.BoolProperty(default=False)
    age_years: bpy.props.FloatProperty(name="Age", get=_get_age_years, set=_set_age_years,
                                       min=1.0, max=90.0, precision=0, description="Age in years")
    height_cm: bpy.props.FloatProperty(name="Height", precision=1)
    mass_kg: bpy.props.FloatProperty(name="Mass", precision=1)
    bmi: bpy.props.FloatProperty(name="BMI", precision=1)
    random_amount: bpy.props.FloatProperty(name="Amount", min=0.0, max=1.0, default=0.35, subtype='FACTOR')
    random_seed: bpy.props.IntProperty(name="Seed", default=1, min=0)
    pose_test: bpy.props.StringProperty(name="Pose test", default="REST")
    fit_target: bpy.props.PointerProperty(
        type=bpy.types.Object, name="Target", poll=lambda self, o: o.type == 'MESH' and o != self.body,
        description="Mesh to fit this character to: a scan or sculpt standing in the A-pose, facing -Y")


CLASSES = (SliderParam, InsideOutCharacter)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.insideout = bpy.props.PointerProperty(type=InsideOutCharacter)


def unregister():
    del bpy.types.Object.insideout
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
