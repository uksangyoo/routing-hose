"""Shard schema v2: segments.

A v1 shard describes one cable in one scene: the peg layout, table pose and shape
family live in the episode header and every transition shares them. Schema v2
adds a **segment**: a maximal run of cycles during which the scene is unchanged.
Every re-lay of the cable (a new task board, or a recovery re-straighten) starts
a new segment, so a mechanics latent can be inferred in one scene (for example
peg-free exploration) and used in another. Three keys are added to v1, none
removed:

  segment_id     (T,K) int32   incremented on every re-lay; per-world because the
                               K worlds are independent and re-lay independently
  segment_kind   (T,K) <U8     "explore" (peg-free clear space) or "task"
  segments_json  scalar        one self-describing record per segment id: kind,
                               shape family, table pose, yaw, reflection, table
                               height, and the peg layout (shared, or per-world)

Because the peg layout lives in the segment record, obstacles may vary within an
episode. ``read_segments`` resolves a v1 shard into a single implicit segment
(``segment_id=0``, ``kind="task"``, pegs from the episode header), so both
versions load through one code path.

The id is recorded explicitly because inferring breaks from state continuity
(``post[t]`` vs ``pre[t+1]``) cannot tell a deliberate re-pose from a solver
artifact, and misses a re-lay that lands the cable near where it was.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field as _field

import numpy as np

SCHEMA_VERSION = 2
SEGMENT_KINDS = ("explore", "task")
KIND_DTYPE = "<U8"                 # fits "explore"
DEFAULT_KIND = "task"
# v1 fallback only: how far post[t] may sit from pre[t+1] and still count as the
# same segment.
CONTINUITY_TOL = 0.01              # [m]

# npz keys that make a shard v2
V2_KEYS = ("segment_id", "segment_kind", "segments_json")


@dataclass
class Segment:
    """One scene: everything that is constant for the cycles carrying this id.

    Peg geometry is held in world metres. ``pegs_k`` is the per-world layout used by
    engines that randomize obstacles per world; when it is None the single
    ``pegs`` layout is shared by all worlds."""

    segment_id: int
    kind: str = DEFAULT_KIND
    table_z: float = 0.75
    shape_kind: str | None = None
    table_xy: tuple | None = None
    yaw_deg: float | None = None
    mirror: bool = False
    pegs: np.ndarray = _field(default_factory=lambda: np.zeros((0, 2), np.float32))
    peg_radii: np.ndarray = _field(default_factory=lambda: np.zeros(0, np.float32))
    peg_heights: np.ndarray = _field(default_factory=lambda: np.zeros(0, np.float32))
    pegs_k: dict | None = None          # {world: (xy, radii, heights)}
    # General obstacle specs: boxes, spheres, capsules, tilted posts
    # and the low wide features that make the ground non-flat. Pegs appear here too, as
    # upright cylinders, so this is a superset of pegs/peg_radii/peg_heights rather than
    # a parallel description. None means the shard predates the general field.
    obstacles: list | None = None

    @property
    def per_env_pegs(self) -> bool:
        return self.pegs_k is not None

    @property
    def is_explore(self) -> bool:
        return self.kind == "explore"

    def peg_arrays(self, k: int = 0):
        """-> (xy (P,2), radii (P,), heights (P,)) in world metres for world ``k``."""
        if self.pegs_k is not None:
            return self.pegs_k.get(int(k), (np.zeros((0, 2), np.float32),
                                            np.zeros(0, np.float32),
                                            np.zeros(0, np.float32)))
        return self.pegs, self.peg_radii, self.peg_heights

    def n_pegs(self, k: int = 0) -> int:
        return len(self.peg_arrays(k)[0])


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def _peg_list_to_arrays(pegs):
    """[{x, y, radius, height}, ...] -> (xy, radii, heights)."""
    if not pegs:
        return (np.zeros((0, 2), np.float32), np.zeros(0, np.float32),
                np.zeros(0, np.float32))
    xy = np.array([[float(p["x"]), float(p["y"])] for p in pegs], np.float32)
    r = np.array([float(p.get("radius", 0.013)) for p in pegs], np.float32)
    h = np.array([float(p.get("height", 0.06)) for p in pegs], np.float32)
    return xy, r, h


def _segment_from_record(rec, default_table_z):
    kind = str(rec.get("kind", DEFAULT_KIND))
    if kind not in SEGMENT_KINDS:
        raise ValueError(f"segment {rec.get('segment_id')}: kind {kind!r} not in "
                         f"{SEGMENT_KINDS}")
    xy, r, h = _peg_list_to_arrays(rec.get("pegs") or [])
    pegs_k = None
    if rec.get("pegs_k") is not None:
        pegs_k = {i: _peg_list_to_arrays(pl or [])
                  for i, pl in enumerate(rec["pegs_k"])}
    tx = rec.get("table_xy")
    return Segment(segment_id=int(rec["segment_id"]), kind=kind,
                   table_z=float(rec.get("table_z", default_table_z)),
                   shape_kind=rec.get("shape_kind"),
                   table_xy=tuple(tx) if tx is not None else None,
                   yaw_deg=(None if rec.get("yaw_deg") is None else float(rec["yaw_deg"])),
                   mirror=bool(rec.get("mirror", False)),
                   pegs=xy, peg_radii=r, peg_heights=h, pegs_k=pegs_k,
                   obstacles=(rec.get("obstacles") or None))


def _v1_segment(z, files, T, K, table_z, obstacles=None):
    """Resolve a v1 shard's episode-header obstacles into one implicit task segment."""
    def arr(name, default_shape, default_val):
        if name in files:
            return z[name].astype(np.float32)
        return np.full(default_shape, default_val, np.float32)

    if "pegs_k" in files:
        pegs_k_raw = z["pegs_k"].astype(np.float32)
        mask_k = z["peg_mask_k"].astype(np.float32)
        sh = pegs_k_raw.shape[:2]
        rk = arr("peg_radii_k", sh, 0.013)
        hk = arr("peg_heights_k", sh, 0.06)
        pegs_k = {}
        for k in range(pegs_k_raw.shape[0]):
            v = np.nonzero(mask_k[k] > 0.5)[0]
            pegs_k[k] = (pegs_k_raw[k][v], rk[k][v], hk[k][v])
        return Segment(0, DEFAULT_KIND, table_z, pegs_k=pegs_k, obstacles=obstacles)
    xy = z["pegs"].reshape(-1, 2).astype(np.float32) if "pegs" in files else np.zeros((0, 2), np.float32)
    P = len(xy)
    return Segment(0, DEFAULT_KIND, table_z, pegs=xy,
                   peg_radii=arr("peg_radii", (P,), 0.013),
                   peg_heights=arr("peg_heights", (P,), 0.06),
                   obstacles=obstacles)


def read_segments(z, T, K, table_z, obstacles=None):
    """Resolve a loaded npz into the segment view, for BOTH schema versions.

    -> (version, {segment_id: Segment}, segment_id (T,K) int32,
        segment_kind (T,K) <U8)

    A v1 shard becomes exactly one task segment covering every cycle, so downstream
    code never branches on the version."""
    files = set(z.files)
    if not V2_KEYS[0] in files:                       # ---- v1 ----
        seg = _v1_segment(z, files, T, K, table_z, obstacles)
        return (1, {0: seg}, np.zeros((T, K), np.int32),
                np.full((T, K), DEFAULT_KIND, KIND_DTYPE))

    missing = [k for k in V2_KEYS if k not in files]
    if missing:
        raise ValueError(f"shard declares segment_id but is missing {missing}; "
                         "a v2 shard needs all of " + ", ".join(V2_KEYS))
    seg_id = z["segment_id"].astype(np.int32)
    seg_kind = np.asarray(z["segment_kind"], dtype=KIND_DTYPE)
    if seg_id.shape != (T, K) or seg_kind.shape != (T, K):
        raise ValueError(f"segment_id {seg_id.shape} / segment_kind {seg_kind.shape} "
                         f"must both be (T,K)={(T, K)}")
    records = json.loads(str(z["segments_json"]))
    segments = {}
    for rec in records:
        s = _segment_from_record(rec, table_z)
        segments[s.segment_id] = s
    unknown = sorted(set(seg_id.reshape(-1).tolist()) - set(segments))
    if unknown:
        raise ValueError(f"segment_id values {unknown} have no record in segments_json")
    # the per-transition kind must agree with the segment record it points at
    for sid, s in segments.items():
        sel = seg_id == sid
        if sel.any() and set(np.unique(seg_kind[sel]).tolist()) != {s.kind}:
            raise ValueError(f"segment {sid}: segment_kind array says "
                             f"{sorted(set(np.unique(seg_kind[sel]).tolist()))} but the "
                             f"record says {s.kind!r}")
    return SCHEMA_VERSION, segments, seg_id, seg_kind


# ---------------------------------------------------------------------------
# writing (used by the data collectors)
# ---------------------------------------------------------------------------
def peg_records(xy, radii=None, heights=None):
    """(P,2) xy [+ radii/heights] -> the JSON peg list a segment record carries."""
    xy = np.asarray(xy, np.float32).reshape(-1, 2)
    P = len(xy)
    radii = np.full(P, 0.013, np.float32) if radii is None else np.asarray(radii, np.float32).reshape(-1)
    heights = np.full(P, 0.06, np.float32) if heights is None else np.asarray(heights, np.float32).reshape(-1)
    return [dict(x=float(xy[i, 0]), y=float(xy[i, 1]),
                 radius=float(radii[i]), height=float(heights[i])) for i in range(P)]


def segment_record(segment_id, kind, *, table_z, pegs=None, pegs_k=None,
                   shape_kind=None, table_xy=None, yaw_deg=None, mirror=False):
    """Build one self-describing segment record.

    ``pegs`` is a JSON peg list (see ``peg_records``) shared by all worlds; ``pegs_k``
    is a list of K such lists for engines that randomize obstacles per world. An
    exploration segment passes ``pegs=[]`` -- peg-free clear space."""
    if kind not in SEGMENT_KINDS:
        raise ValueError(f"kind {kind!r} not in {SEGMENT_KINDS}")
    rec = dict(segment_id=int(segment_id), kind=str(kind), table_z=float(table_z),
               shape_kind=shape_kind, mirror=bool(mirror),
               table_xy=(None if table_xy is None else [float(table_xy[0]), float(table_xy[1])]),
               yaw_deg=(None if yaw_deg is None else float(yaw_deg)),
               pegs=list(pegs or []))
    if pegs_k is not None:
        rec["pegs_k"] = [list(pl or []) for pl in pegs_k]
    return rec


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate(z):
    """-> (version, [problem strings]). Never raises: a shard that fails to resolve
    is reported, not thrown, so a caller can print every problem at once."""
    files = set(z.files)
    problems = []
    if "pre" not in files:
        return 0, ["missing 'pre'"]
    T, K = z["pre"].shape[:2]
    declared = [k for k in V2_KEYS if k in files]
    if not declared:
        return 1, problems
    if len(declared) != len(V2_KEYS):
        problems.append(f"partial v2: has {declared}, missing "
                        f"{[k for k in V2_KEYS if k not in files]}")
        return 1, problems
    try:
        table_z = 0.75
        if "meta_json" in files:
            table_z = float(json.loads(str(z["meta_json"])).get("table_z", 0.75))
        version, segments, seg_id, seg_kind = read_segments(z, T, K, table_z)
    except Exception as e:                                  # noqa: BLE001
        return SCHEMA_VERSION, [f"unreadable v2 segments: {type(e).__name__}: {e}"]
    kinds = {s.kind for s in segments.values()}
    if not kinds <= set(SEGMENT_KINDS):
        problems.append(f"unknown segment kinds {sorted(kinds - set(SEGMENT_KINDS))}")
    for sid, s in sorted(segments.items()):
        if s.is_explore and any(s.n_pegs(k) for k in range(K)):
            problems.append(f"segment {sid} is 'explore' but carries obstacles; "
                            "exploration is peg-free clear space")
    # segment ids must be non-decreasing along cycles within a world: a segment is a
    # maximal run, so a revisited id means the run was split
    for k in range(K):
        col = seg_id[:, k]
        if (np.diff(col) < 0).any():
            problems.append(f"world {k}: segment_id decreases along cycles ({col.tolist()})")
        seen, prev = set(), None
        for v in col.tolist():
            if v != prev and v in seen:
                problems.append(f"world {k}: segment_id {v} is not one contiguous run")
                break
            seen.add(v)
            prev = v
    return version, problems


