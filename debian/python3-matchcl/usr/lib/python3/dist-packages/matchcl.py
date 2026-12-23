# SPDX-License-Identifier: Unlicense
"""libmatchcl: learned image matching with OpenCL -- the Python module.

A ctypes wrapper of the C API (include/matchcl.h): it finds the shared
library (ctypes.util.find_library("matchcl"), or $MATCHCL_LIBRARY),
checks its ABI at import, and wraps the calls:

    import matchcl
    import numpy as np

    with matchcl.Context() as ctx:
        m = ctx.load("roma_v2ref")
        matches = m.match(query, reference, window=64)
        est = matchcl.estimate(matches, model="affine",
                               method="superansac", threshold=3.0)
        print(est.ninliers, est.rmse)

Images are numpy arrays: (rows, cols) grey or (rows, cols, 1 or 3)
bands, of uint8 (0..255), uint16 (0..65535) or float32 (0..1) values;
a (rows, cols) uint8 or bool validity mask goes with the `valid=`
argument of match and dense. Non-contiguous arrays are made contiguous
once; float32 images are referenced by the library (kept alive here for
the call), u8 and u16 images are converted inside it.

C errors become matchcl.Error with the library's message; progress and
log callbacks can be Python callables (Context(progress=..., log=...)).
The handles are freed by the context managers and, as a backstop, by
the objects' __del__.

No PyTorch, CUDA or GDAL at run time; the numpy arrays go by pointer.
"""

import ctypes
import ctypes.util
import os

import numpy as np

__all__ = [
    "Error",
    "Context",
    "Matcher",
    "Matches",
    "Field",
    "Estimate",
    "WeightInfo",
    "estimate",
    "weights_status",
    "fetch",
    "download",
    "list_devices",
    "models_dir",
    "version",
    "abi_version",
    "MATCHERS",
    "MODELS",
    "METHODS",
    "OK",
    "EINVAL",
    "ENOMEM",
    "ENOENT",
    "EIO",
    "EFORMAT",
    "EOPENCL",
    "EOFFLINE",
    "EINTERNAL",
    "EOPTIN",
]

# The ABI the module was written against (MATCHCL_ABI_VERSION of the
# header); the import fails loudly when the library differs.
MATCHCL_ABI_VERSION = 1

# enum matchcl_error
OK = 0
EINVAL = -1
ENOMEM = -2
ENOENT = -3
EIO = -4
EFORMAT = -5
EOPENCL = -6
EOFFLINE = -7
EINTERNAL = -8
EOPTIN = -9

# enum matchcl_matcher, by the names the command and this module use.
MATCHERS = (
    "roma_v2ref",
    "roma",
    "eloftr",
    "matchanything",
    "matchanything_roma",
    "disk",
)
# enum matchcl_model and enum matchcl_method.
MODELS = ("similarity", "affine", "homography", "poly2", "poly3")
METHODS = ("ransac", "magsac", "gcransac", "superansac")
_WEIGHT_STATES = ("missing", "present", "optin")


class Error(Exception):
    """A library call failed: its negative MATCHCL_E* code and its
    message (code is None when the call failed through a NULL result
    instead of a code)."""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code
        self.msg = msg


# ---- the shared library -------------------------------------------------


def _find_library():
    path = os.environ.get("MATCHCL_LIBRARY")
    if path:
        if not os.path.exists(path):
            raise OSError("MATCHCL_LIBRARY points at <%s>, which does not exist" % path)
        return path
    path = ctypes.util.find_library("matchcl")
    if not path:
        raise OSError(
            "libmatchcl not found: install it, or set MATCHCL_LIBRARY "
            "to the libmatchcl.so.0 to load"
        )
    return path


class _CtxOptions(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_char_p),
        ("platform", ctypes.c_char_p),
        ("profile", ctypes.c_int),
        ("precision", ctypes.c_int),
        ("verbose", ctypes.c_int),
        ("progress", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_double,
                                      ctypes.c_char_p)),
        ("progress_user", ctypes.c_void_p),
        ("log", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_char_p)),
        ("log_user", ctypes.c_void_p),
        ("metamonitor", ctypes.c_int),
    ]


class _MatcherOptions(ctypes.Structure):
    _fields_ = [
        ("min_cert", ctypes.c_float),
        ("features", ctypes.c_int),
        ("threshold", ctypes.c_float),
        ("area_ratio", ctypes.c_double),
        ("search_expansion", ctypes.c_double),
        ("ransac_iters", ctypes.c_int),
        ("min_inliers", ctypes.c_int),
        ("min_confidence", ctypes.c_double),
        ("force_seed_mnn", ctypes.c_int),
        ("paths", ctypes.POINTER(ctypes.c_char_p)),
    ]


class _MatchOptions(ctypes.Structure):
    _fields_ = [
        ("tile", ctypes.c_int),
        ("overlap", ctypes.c_int),
        ("certainty", ctypes.c_double),
        ("num", ctypes.c_int),
        ("seed", ctypes.c_ulonglong),
        ("max_cycle", ctypes.c_double),
        ("window", ctypes.c_int),
        ("dedup_radius", ctypes.c_int),
    ]


class _SearchOptions(ctypes.Structure):
    _fields_ = [
        ("match", _MatchOptions),
        ("stride", ctypes.c_int),
        ("keep_score", ctypes.c_double),
    ]


class _EstimateOptions(ctypes.Structure):
    _fields_ = [
        ("model", ctypes.c_int),
        ("method", ctypes.c_int),
        ("threshold", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("min_iters", ctypes.c_int),
        ("max_iters", ctypes.c_int),
        ("spacing", ctypes.c_double),
        ("scale_bound", ctypes.c_double),
        ("gc_lambda", ctypes.c_double),
        ("gc_radius", ctypes.c_double),
        ("gc_neighbours", ctypes.c_int),
        ("seed", ctypes.c_ulonglong),
    ]


class _Transform(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("sn", ctypes.c_double * 3),
        ("rn", ctypes.c_double * 3),
        ("c", ctypes.c_double * 20),
    ]


class _Estimate(ctypes.Structure):
    _fields_ = [
        ("model", _Transform),
        ("inverse", _Transform),
        ("has_inverse", ctypes.c_int),
        ("ok", ctypes.c_int),
        ("iters", ctypes.c_int),
        ("n", ctypes.c_int),
        ("ninliers", ctypes.c_int),
        ("inlier", ctypes.POINTER(ctypes.c_ubyte)),
        ("residual", ctypes.POINTER(ctypes.c_double)),
        ("weight", ctypes.POINTER(ctypes.c_double)),
        ("loo", ctypes.POINTER(ctypes.c_double)),
    ]


class _Matches(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int),
        ("x1", ctypes.POINTER(ctypes.c_double)),
        ("y1", ctypes.POINTER(ctypes.c_double)),
        ("x2", ctypes.POINTER(ctypes.c_double)),
        ("y2", ctypes.POINTER(ctypes.c_double)),
        ("cost", ctypes.POINTER(ctypes.c_float)),
        ("sd", ctypes.POINTER(ctypes.c_float)),
        ("cycle", ctypes.POINTER(ctypes.c_float)),
    ]


class _Field(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int),
        ("cols", ctypes.c_int),
        ("dx", ctypes.POINTER(ctypes.c_float)),
        ("dy", ctypes.POINTER(ctypes.c_float)),
        ("cert", ctypes.POINTER(ctypes.c_float)),
        ("sd", ctypes.POINTER(ctypes.c_float)),
    ]


class _Image(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int),
        ("cols", ctypes.c_int),
        ("bands", ctypes.c_int),
        ("stride", ctypes.c_size_t),
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("valid", ctypes.POINTER(ctypes.c_ubyte)),
        ("owned", ctypes.c_int),
    ]


# The library's weights info holds a PATH_MAX-wide path, and PATH_MAX
# is platform-dependent (4096 on glibc, 1024 on macOS), so the field
# is sized from this platform's own answer.
try:
    _PATH_MAX = os.pathconf("/", "PC_PATH_MAX")
except (OSError, ValueError, AttributeError):
    _PATH_MAX = 4096


class _WeightsInfo(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_char * _PATH_MAX),
        ("url", ctypes.c_char * 512),
        ("sha256", ctypes.c_char * 65),
        ("state", ctypes.c_int),  # enum matchcl_weights_state
        ("size", ctypes.c_longlong),
    ]


class _DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("platform", ctypes.c_char * 128),
        ("is_gpu", ctypes.c_int),
    ]


class _MatcherInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("dense", ctypes.c_int),
        ("has_sd", ctypes.c_int),
        ("cycle", ctypes.c_int),
        ("multiple", ctypes.c_int),
    ]


_lib = ctypes.CDLL(_find_library())

_c_int = ctypes.c_int
_c_dbl = ctypes.c_double
_c_str = ctypes.c_char_p
_c_sz = ctypes.c_size_t

_lib.matchcl_version.restype = _c_str
_lib.matchcl_abi_version.restype = _c_int
_lib.matchcl_matcher_parse.argtypes = [_c_str]
_lib.matchcl_matcher_parse.restype = _c_int
_lib.matchcl_matcher_name.argtypes = [_c_int]
_lib.matchcl_matcher_name.restype = _c_str
_lib.matchcl_weights_count.argtypes = [_c_int]
_lib.matchcl_weights_count.restype = _c_int
_lib.matchcl_weights_status.argtypes = [_c_int, ctypes.POINTER(_WeightsInfo),
                                        _c_int]
_lib.matchcl_weights_status.restype = _c_int
_lib.matchcl_weights_fetch.argtypes = [_c_int, _c_int]
_lib.matchcl_weights_fetch.restype = _c_int
_lib.matchcl_download.argtypes = [
    _c_str,
    _c_str,
    ctypes.c_longlong,
    _c_str,
    _c_str,
    _c_sz,
]
_lib.matchcl_download.restype = _c_int
_lib.matchcl_model_parse.argtypes = [_c_str]
_lib.matchcl_model_parse.restype = _c_int
_lib.matchcl_method_parse.argtypes = [_c_str]
_lib.matchcl_method_parse.restype = _c_int
_lib.matchcl_model_name.argtypes = [_c_int]
_lib.matchcl_model_name.restype = _c_str
_lib.matchcl_method_name.argtypes = [_c_int]
_lib.matchcl_method_name.restype = _c_str
_lib.matchcl_estimate_options_default.argtypes = [
    ctypes.POINTER(_EstimateOptions)]
_lib.matchcl_estimate.argtypes = [ctypes.POINTER(_c_dbl), _c_int,
                                  ctypes.POINTER(ctypes.c_float),
                                  ctypes.POINTER(_EstimateOptions),
                                  ctypes.POINTER(ctypes.POINTER(_Estimate)),
                                  _c_str, _c_sz]
_lib.matchcl_estimate.restype = _c_int
_lib.matchcl_estimate_matches.argtypes = [ctypes.POINTER(_Matches),
                                          ctypes.POINTER(_EstimateOptions),
                                          ctypes.POINTER(ctypes.POINTER(_Estimate)),
                                          _c_str, _c_sz]
_lib.matchcl_estimate_matches.restype = _c_int
_lib.matchcl_estimate_free.argtypes = [ctypes.POINTER(_Estimate)]
_lib.matchcl_model_apply.argtypes = [ctypes.POINTER(_Transform), _c_dbl, _c_dbl,
                                     ctypes.POINTER(_c_dbl),
                                     ctypes.POINTER(_c_dbl)]
_lib.matchcl_model_apply.restype = _c_int
_lib.matchcl_model_plausible.argtypes = [ctypes.POINTER(_Transform), _c_dbl,
                                         _c_dbl, _c_dbl]
_lib.matchcl_model_plausible.restype = _c_int
_lib.matchcl_profile_parse.argtypes = [_c_str]
_lib.matchcl_profile_parse.restype = _c_int
_lib.matchcl_precision_parse.argtypes = [_c_str]
_lib.matchcl_precision_parse.restype = _c_int
_lib.matchcl_ctx_options_default.argtypes = [ctypes.POINTER(_CtxOptions)]
_lib.matchcl_ctx_create.argtypes = [ctypes.POINTER(_CtxOptions), _c_str, _c_sz]
_lib.matchcl_ctx_create.restype = ctypes.c_void_p
_lib.matchcl_ctx_destroy.argtypes = [ctypes.c_void_p]
_lib.matchcl_ctx_device_name.argtypes = [ctypes.c_void_p]
_lib.matchcl_ctx_device_name.restype = _c_str
_lib.matchcl_ctx_platform_name.argtypes = [ctypes.c_void_p]
_lib.matchcl_ctx_platform_name.restype = _c_str
_lib.matchcl_ctx_profile.argtypes = [ctypes.c_void_p]
_lib.matchcl_ctx_profile.restype = _c_int
_lib.matchcl_ctx_profile_reason.argtypes = [ctypes.c_void_p]
_lib.matchcl_ctx_profile_reason.restype = _c_str
_lib.matchcl_list_devices.argtypes = [ctypes.POINTER(_DeviceInfo), _c_int,
                                      _c_str, _c_sz]
_lib.matchcl_list_devices.restype = _c_int
_lib.matchcl_default_models_dir.argtypes = [_c_str, _c_sz]
_lib.matchcl_image_from_array.argtypes = [ctypes.c_void_p, _c_int, _c_int,
                                          _c_int, _c_int, _c_sz,
                                          ctypes.POINTER(ctypes.c_ubyte),
                                          ctypes.POINTER(_Image), _c_str,
                                          _c_sz]
_lib.matchcl_image_from_array.restype = _c_int
_lib.matchcl_image_free.argtypes = [ctypes.POINTER(_Image)]
_lib.matchcl_matcher_options_default.argtypes = [ctypes.POINTER(_MatcherOptions)]
_lib.matchcl_matcher_load.argtypes = [ctypes.c_void_p, _c_int,
                                      ctypes.POINTER(_MatcherOptions),
                                      ctypes.POINTER(ctypes.c_void_p), _c_str,
                                      _c_sz]
_lib.matchcl_matcher_load.restype = _c_int
_lib.matchcl_matcher_free.argtypes = [ctypes.c_void_p]
_lib.matchcl_matcher_info.argtypes = [ctypes.c_void_p,
                                      ctypes.POINTER(_MatcherInfo), _c_str,
                                      _c_sz]
_lib.matchcl_matcher_info.restype = _c_int
_lib.matchcl_match_options_default.argtypes = [ctypes.POINTER(_MatchOptions)]
_lib.matchcl_match.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Image),
                               ctypes.POINTER(_Image),
                               ctypes.POINTER(_MatchOptions),
                               ctypes.POINTER(ctypes.POINTER(_Matches)),
                               _c_str, _c_sz]
_lib.matchcl_match.restype = _c_int
_lib.matchcl_matches_free.argtypes = [ctypes.POINTER(_Matches)]
_lib.matchcl_dense.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Image),
                               ctypes.POINTER(_Image),
                               ctypes.POINTER(_MatchOptions),
                               ctypes.POINTER(ctypes.POINTER(_Field)),
                               _c_str, _c_sz]
_lib.matchcl_dense.restype = _c_int
_lib.matchcl_match_dense.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Image),
                                     ctypes.POINTER(_Image),
                                     ctypes.POINTER(_MatchOptions),
                                     ctypes.POINTER(ctypes.POINTER(_Matches)),
                                     ctypes.POINTER(ctypes.POINTER(_Field)),
                                     _c_str, _c_sz]
_lib.matchcl_match_dense.restype = _c_int
_lib.matchcl_search_options_default.argtypes = [ctypes.POINTER(_SearchOptions)]
_lib.matchcl_search.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Image),
                                ctypes.POINTER(_Image),
                                ctypes.POINTER(_SearchOptions),
                                ctypes.POINTER(ctypes.POINTER(_Matches)),
                                _c_str, _c_sz]
_lib.matchcl_search.restype = _c_int
_lib.matchcl_field_free.argtypes = [ctypes.POINTER(_Field)]
_lib.matchcl_write_json.argtypes = [ctypes.POINTER(_Matches), _c_str, _c_str,
                                    _c_sz]
_lib.matchcl_write_json.restype = _c_int
_lib.matchcl_write_npz.argtypes = [ctypes.POINTER(_Matches), _c_str, _c_str,
                                   _c_sz]
_lib.matchcl_write_npz.restype = _c_int


def _errbuf(n=512):
    return ctypes.create_string_buffer(n)


def _msg(buf):
    return buf.value.decode("utf-8", "replace")


def _check(rc, buf):
    if rc != OK:
        raise Error(rc, _msg(buf))


def version():
    """The library version, as a string."""
    return _lib.matchcl_version().decode()


def abi_version():
    """The library ABI, as an int."""
    return _lib.matchcl_abi_version()


# Fail loudly on an ABI the module does not know: the struct layouts
# above are written against MATCHCL_ABI_VERSION.
ABI = abi_version()
if ABI != MATCHCL_ABI_VERSION:
    raise Error(
        None,
        "libmatchcl %s has ABI %d, this module was written against ABI %d"
        % (version(), ABI, MATCHCL_ABI_VERSION),
    )


def _matcher_kind(name):
    kind = _lib.matchcl_matcher_parse(name.encode())
    if kind < 0:
        raise Error(EINVAL, "unknown matcher <%s> (one of: %s)"
                    % (name, ", ".join(MATCHERS)))
    return kind


def _model_id(name):
    mid = _lib.matchcl_model_parse(name.encode())
    if mid < 0:
        raise Error(EINVAL, "unknown model <%s> (one of: %s)"
                    % (name, ", ".join(MODELS)))
    return mid


def _method_id(name):
    mid = _lib.matchcl_method_parse(name.encode())
    if mid < 0:
        raise Error(EINVAL, "unknown method <%s> (one of: %s)"
                    % (name, ", ".join(METHODS)))
    return mid


def _profile_id(profile):
    if isinstance(profile, int):
        return profile
    p = _lib.matchcl_profile_parse(profile.encode())
    if p < 0:
        raise Error(EINVAL, "unknown profile <%s> (auto, cpu, igpu, dgpu, egpu)"
                    % profile)
    return p


def _precision_id(precision):
    if isinstance(precision, int):
        return precision
    p = _lib.matchcl_precision_parse(precision.encode())
    if p < 0:
        raise Error(EINVAL, "unknown precision <%s> (fp32, fp16)" % precision)
    return p


# ---- images ---------------------------------------------------------------

_DTYPE_OF = {
    np.dtype(np.uint8): 1,    # MATCHCL_U8
    np.dtype(np.uint16): 2,   # MATCHCL_U16
    np.dtype(np.float32): 0,  # MATCHCL_F32
}


class _ImageRef:
    """One image of a run: the C struct plus the references that keep
    the numpy buffers and the validity mask alive for the call."""

    def __init__(self, arr, valid=None):
        a = np.asarray(arr)
        if a.dtype not in _DTYPE_OF:
            raise Error(
                EINVAL,
                "image values must be uint8, uint16 or float32, not %s"
                % a.dtype,
            )
        if a.ndim == 2:
            a = a[:, :, np.newaxis]
        if a.ndim != 3 or a.shape[2] not in (1, 3):
            raise Error(EINVAL, "image must be (rows, cols) or "
                                "(rows, cols, 1 or 3), not %s" % (a.shape,))
        if not a.flags.c_contiguous:
            a = np.ascontiguousarray(a)
        self.arr = a
        self.valid_arr = None
        valid_ptr = None
        if valid is not None:
            v = np.ascontiguousarray(np.asarray(valid).astype(np.uint8))
            if v.shape != a.shape[:2]:
                raise Error(EINVAL, "validity mask must be (rows, cols), "
                                    "not %s" % (v.shape,))
            self.valid_arr = v
            valid_ptr = v.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        rows, cols, bands = a.shape
        img = _Image()
        err = _errbuf()
        rc = _lib.matchcl_image_from_array(
            a.ctypes.data, _DTYPE_OF[a.dtype], bands, rows, cols,
            a.strides[0] // a.itemsize, valid_ptr, ctypes.byref(img), err,
            ctypes.sizeof(err),
        )
        _check(rc, err)
        self.img = img

    def close(self):
        if getattr(self, "img", None) is not None and self.img.owned:
            _lib.matchcl_image_free(ctypes.byref(self.img))
        self.img = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---- results --------------------------------------------------------------


def _fview(ptr, n):
    if not ptr:
        return None
    return np.ctypeslib.as_array(
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=(n,))


def _dview(ptr, n):
    if not ptr:
        return None
    return np.ctypeslib.as_array(
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_double)), shape=(n,))


class Matches:
    """The matches of a run, in cells: the numpy views xa, ya (in A) and
    xb, yb (in B) -- float64, the cells the matchers interpolated to a
    fraction of one -- cost (lower is better), and sd and cycle where
    the matcher gives them (None otherwise), float32. The views
    reference the library's arrays: they are valid while the Matches
    object is, and freed by close() (and by __del__ as a backstop)."""

    def __init__(self, p):
        self._p = p
        c = p.contents
        self.n = c.n
        self.xa = _dview(c.x1, self.n)
        self.ya = _dview(c.y1, self.n)
        self.xb = _dview(c.x2, self.n)
        self.yb = _dview(c.y2, self.n)
        self.cost = _fview(c.cost, self.n)
        self.sd = _fview(c.sd, self.n)
        self.cycle = _fview(c.cycle, self.n)

    def close(self):
        if getattr(self, "_p", None):
            _lib.matchcl_matches_free(self._p)
            self._p = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Field:
    """The dense shift field of a run: dx, dy (the shift to B in cells,
    NAN where there is no match), cert (0..1) and sd (None where the
    matcher gives none), each (rows, cols). The views reference the
    library's arrays and are freed by close() and __del__."""

    def __init__(self, p):
        self._p = p
        c = p.contents
        self.rows = c.rows
        self.cols = c.cols
        shape = (self.rows, self.cols)
        self.dx = _reshape(c.dx, shape)
        self.dy = _reshape(c.dy, shape)
        self.cert = _reshape(c.cert, shape)
        self.sd = _reshape(c.sd, shape)

    def close(self):
        if getattr(self, "_p", None):
            _lib.matchcl_field_free(self._p)
            self._p = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _reshape(ptr, shape):
    if not ptr:
        return None
    a = np.ctypeslib.as_array(
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=shape)
    return a


class Estimate:
    """A fitted transformation: the model's type and coefficients, the
    per-point inlier flags, residuals, weights and leave-one-out
    residuals (numpy views or copies, as noted), the iteration count,
    and apply() / apply_inverse() / plausible() through the library."""

    def __init__(self, p):
        self._p = p
        c = p.contents
        self.ok = bool(c.ok)
        self.iters = c.iters
        self.n = c.n
        self.ninliers = c.ninliers
        self.has_inverse = bool(c.has_inverse)
        self.model_type = _lib.matchcl_model_name(c.model.type).decode()
        self.coefficients = np.array(c.model.c[:], dtype=np.float64)
        self.sn = np.array(c.model.sn[:], dtype=np.float64)
        self.rn = np.array(c.model.rn[:], dtype=np.float64)
        self._transform = c.model
        self._inverse = c.inverse
        n = self.n
        if c.inlier:
            self.inlier = np.ctypeslib.as_array(
                ctypes.cast(c.inlier, ctypes.POINTER(ctypes.c_ubyte)),
                shape=(n,)).astype(bool)
        else:
            self.inlier = np.zeros(n, dtype=bool)
        self.residual = _dview(c.residual, n)
        self.weight = _dview(c.weight, n)
        self.loo = _dview(c.loo, n)

    @property
    def rmse(self):
        """The root mean square residual of the inliers, data units
        (NAN when no model was found)."""
        if not self.ok or self.ninliers == 0 or self.residual is None:
            return float("nan")
        r = self.residual[self.inlier]
        return float(np.sqrt(np.mean(r * r)))

    def apply(self, x, y):
        """Map (x, y) of the image through the model: (X, Y). Scalars
        give scalars back, arrays give arrays."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        scalar = x.ndim == 0 and y.ndim == 0
        xf = np.atleast_1d(x).ravel()
        yf = np.atleast_1d(y).ravel()
        if xf.shape != yf.shape:
            raise Error(EINVAL, "x and y must have the same shape")
        X = np.empty(xf.shape)
        Y = np.empty(yf.shape)
        err = _errbuf(256)
        for i in range(xf.size):
            xx, yy = ctypes.c_double(), ctypes.c_double()
            rc = _lib.matchcl_model_apply(
                ctypes.byref(self._transform), xf[i], yf[i],
                ctypes.byref(xx), ctypes.byref(yy))
            _check(rc, err)
            X[i] = xx.value
            Y[i] = yy.value
        if scalar:
            return float(X[0]), float(Y[0])
        return X, Y

    def apply_inverse(self, x, y):
        """Map (X, Y) of the reference back through the inverse model
        (when it has one): (x, y). Scalars give scalars back, arrays
        give arrays."""
        if not self.has_inverse:
            raise Error(EINVAL, "the model has no inverse")
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        scalar = x.ndim == 0 and y.ndim == 0
        xf = np.atleast_1d(x).ravel()
        yf = np.atleast_1d(y).ravel()
        if xf.shape != yf.shape:
            raise Error(EINVAL, "x and y must have the same shape")
        X = np.empty(xf.shape)
        Y = np.empty(yf.shape)
        err = _errbuf(256)
        for i in range(xf.size):
            xx, yy = ctypes.c_double(), ctypes.c_double()
            rc = _lib.matchcl_model_apply(
                ctypes.byref(self._inverse), xf[i], yf[i],
                ctypes.byref(xx), ctypes.byref(yy))
            _check(rc, err)
            X[i] = xx.value
            Y[i] = yy.value
        if scalar:
            return float(X[0]), float(Y[0])
        return X, Y

    def plausible(self, x, y, bound=2.0):
        """Whether the model is plausible at (x, y): its Jacobian there
        preserves orientation and its singular values lie within
        [1 / bound, bound]."""
        return bool(_lib.matchcl_model_plausible(
            ctypes.byref(self._transform), float(x), float(y), float(bound)))

    def close(self):
        if getattr(self, "_p", None):
            _lib.matchcl_estimate_free(self._p)
            self._p = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _dview(ptr, n):
    if not ptr:
        return None
    return np.ctypeslib.as_array(
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_double)), shape=(n,))


def estimate(matches, model="affine", method="superansac", threshold=None,
             confidence=None, min_iters=None, max_iters=None, spacing=None,
             scale_bound=None, gc_lambda=None, gc_radius=None,
             gc_neighbours=None, seed=None, cost=None):
    """Fit a model to matches (a Matches object) or to raw points
    (an (n, 4) array of x, y, X, Y, in data units, with an optional
    (n,) cost ranking them for PROSAC).

    threshold is required and positive: the largest inlier residual,
    in the data units of the points (the command's default is three
    cells of the images). model is one of MODELS, method one of
    METHODS; the other arguments override the defaults when given.

    A fit that finds no plausible model is a result, not an error: the
    Estimate has ok = False. The estimate is freed by close() and by
    __del__."""
    opts = _EstimateOptions()
    _lib.matchcl_estimate_options_default(ctypes.byref(opts))
    opts.model = _model_id(model)
    opts.method = _method_id(method)
    if threshold is None:
        raise Error(EINVAL, "estimate: threshold is required (the largest "
                            "inlier residual, in the data units of the "
                            "points)")
    opts.threshold = float(threshold)
    for name, value in (
        ("confidence", confidence),
        ("min_iters", min_iters),
        ("max_iters", max_iters),
        ("spacing", spacing),
        ("scale_bound", scale_bound),
        ("gc_lambda", gc_lambda),
        ("gc_radius", gc_radius),
        ("gc_neighbours", gc_neighbours),
        ("seed", seed),
    ):
        if value is not None:
            setattr(opts, name, value)
    err = _errbuf()
    est = ctypes.POINTER(_Estimate)()
    if isinstance(matches, Matches):
        rc = _lib.matchcl_estimate_matches(
            matches._p, ctypes.byref(opts), ctypes.byref(est), err,
            ctypes.sizeof(err))
    else:
        pts = np.ascontiguousarray(np.asarray(matches, dtype=np.float64))
        if pts.ndim != 2 or pts.shape[1] != 4:
            raise Error(EINVAL, "points must be an (n, 4) array of "
                                "x, y, X, Y, not %s" % (pts.shape,))
        cost_ptr = None
        cost_arr = None
        if cost is not None:
            cost_arr = np.ascontiguousarray(np.asarray(cost, dtype=np.float32))
            if cost_arr.shape != (pts.shape[0],):
                raise Error(EINVAL, "cost must have one value per point")
            cost_ptr = cost_arr.ctypes.data_as(
                ctypes.POINTER(ctypes.c_float))
        rc = _lib.matchcl_estimate(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pts.shape[0], cost_ptr, ctypes.byref(opts), ctypes.byref(est),
            err, ctypes.sizeof(err))
    _check(rc, err)
    return Estimate(est)


# ---- the context and its matchers -----------------------------------------


class Context:
    """One library session on one device.

    device is "auto", "gpu" or "cpu" (or $MATCHCL_DEVICE); profile one
    of "auto", "cpu", "igpu", "dgpu", "egpu"; precision "fp32" or
    "fp16"; verbose 0..3; metamonitor 1 (the default) lets the context
    report to MetaMonitor while it runs. progress(fraction, stage) and
    log(level, msg) are Python callables for the long calls. The context
    is freed by close() and by the context manager protocol."""

    def __init__(self, device=None, platform=None, profile="auto",
                 precision="fp32", verbose=1, metamonitor=True,
                 progress=None, log=None):
        self._progress_cb = None
        self._log_cb = None
        opts = _CtxOptions()
        _lib.matchcl_ctx_options_default(ctypes.byref(opts))
        if device is not None:
            opts.device = device.encode()
        if platform is not None:
            opts.platform = platform.encode()
        opts.profile = _profile_id(profile)
        opts.precision = _precision_id(precision)
        opts.verbose = int(verbose)
        opts.metamonitor = int(bool(metamonitor))
        if progress is not None:
            self._progress_cb = _PROGRESS_FN(_wrap_progress(progress))
            opts.progress = self._progress_cb
        if log is not None:
            self._log_cb = _LOG_FN(_wrap_log(log))
            opts.log = self._log_cb
        self._ctx = None
        err = _errbuf()
        ctx = _lib.matchcl_ctx_create(ctypes.byref(opts), err,
                                      ctypes.sizeof(err))
        if not ctx:
            raise Error(None, _msg(err) or "no OpenCL device")
        self._ctx = ctx

    @property
    def device_name(self):
        return _lib.matchcl_ctx_device_name(self._ctx).decode()

    @property
    def platform_name(self):
        return _lib.matchcl_ctx_platform_name(self._ctx).decode()

    @property
    def profile(self):
        return _lib.matchcl_ctx_profile(self._ctx)

    @property
    def profile_reason(self):
        return _lib.matchcl_ctx_profile_reason(self._ctx).decode()

    def load(self, matcher="roma_v2ref", min_cert=0.0, features=0,
             threshold=0.0, paths=None, area_ratio=0.0, search_expansion=0.0,
             ransac_iters=0, min_inliers=0, min_confidence=0.0,
             force_seed_mnn=0):
        """Load a matcher's weights onto the device: a Matcher. The
        matcher holds the context alive; min_cert, features and
        threshold are the matcher options (0 takes the defaults), the
        AdaLAM options are DISK's (0 takes each default), and paths
        gives the weights of each file (weights_status' order; None
        entries resolve as usual)."""
        return Matcher(self, matcher, min_cert=min_cert, features=features,
                       threshold=threshold, paths=paths,
                       area_ratio=area_ratio,
                       search_expansion=search_expansion,
                       ransac_iters=ransac_iters, min_inliers=min_inliers,
                       min_confidence=min_confidence,
                       force_seed_mnn=force_seed_mnn)

    def close(self):
        if getattr(self, "_ctx", None):
            _lib.matchcl_ctx_destroy(self._ctx)
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _wrap_progress(fn):
    def cb(user, fraction, stage):
        try:
            fn(fraction, stage.decode("utf-8", "replace") if stage else "")
        except Exception:
            pass  # a callback must not raise through C

    return cb


def _wrap_log(fn):
    def cb(user, level, msg):
        try:
            fn(level, msg.decode("utf-8", "replace") if msg else "")
        except Exception:
            pass

    return cb


# The callback function types, named once (the trampoline objects above
# must stay alive on the Context, which holds them).
_PROGRESS_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_double,
                                ctypes.c_char_p)
_LOG_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int,
                           ctypes.c_char_p)


class Matcher:
    """A loaded matcher: match(a, b, ...) and dense(a, b) over numpy
    images. The matcher holds its context alive; freed by close() and
    by __del__ as a backstop. Close a matcher before its context."""

    def __init__(self, ctx, name, min_cert=0.0, features=0, threshold=0.0,
                 paths=None, area_ratio=0.0, search_expansion=0.0,
                 ransac_iters=0, min_inliers=0, min_confidence=0.0,
                 force_seed_mnn=0):
        self._ctx = ctx  # keep the context alive
        opts = _MatcherOptions()
        _lib.matchcl_matcher_options_default(ctypes.byref(opts))
        opts.min_cert = float(min_cert)
        opts.features = int(features)
        opts.threshold = float(threshold)
        opts.area_ratio = float(area_ratio)
        opts.search_expansion = float(search_expansion)
        opts.ransac_iters = int(ransac_iters)
        opts.min_inliers = int(min_inliers)
        opts.min_confidence = float(min_confidence)
        opts.force_seed_mnn = int(force_seed_mnn)
        path_arr = None
        if paths is not None:
            # The load is synchronous: the array lives through the call.
            path_arr = (ctypes.c_char_p * len(paths))(
                *[p.encode() if isinstance(p, str) else p for p in paths])
            opts.paths = path_arr
        err = _errbuf()
        m = ctypes.c_void_p()
        rc = _lib.matchcl_matcher_load(ctx._ctx, _matcher_kind(name),
                                       ctypes.byref(opts), ctypes.byref(m),
                                       err, ctypes.sizeof(err))
        _check(rc, err)
        self._m = m

    @property
    def info(self):
        """(name, dense, has_sd, cycle, multiple) of the matcher."""
        info = _MatcherInfo()
        err = _errbuf()
        rc = _lib.matchcl_matcher_info(self._m, ctypes.byref(info), err,
                                       ctypes.sizeof(err))
        _check(rc, err)
        return (info.name.decode() if info.name else None,
                bool(info.dense), bool(info.has_sd), bool(info.cycle),
                info.multiple)

    def _run(self, a, b, valid_a, valid_b, opts, dense):
        ia = _ImageRef(a, valid_a)
        ib = _ImageRef(b, valid_b)
        err = _errbuf()
        try:
            if dense:
                out = ctypes.POINTER(_Field)()
                rc = _lib.matchcl_dense(
                    self._m, ctypes.byref(ia.img), ctypes.byref(ib.img),
                    ctypes.byref(opts), ctypes.byref(out), err,
                    ctypes.sizeof(err))
                _check(rc, err)
                return Field(out)
            out = ctypes.POINTER(_Matches)()
            rc = _lib.matchcl_match(
                self._m, ctypes.byref(ia.img), ctypes.byref(ib.img),
                ctypes.byref(opts), ctypes.byref(out), err,
                ctypes.sizeof(err))
            _check(rc, err)
            return Matches(out)
        finally:
            ia.close()
            ib.close()

    def match(self, a, b, valid=None, valid_b=None, tile=1024, overlap=0,
              certainty=None, threshold=None, num=0, seed=0, max_cycle=0.0,
              window=0, dedup_radius=0):
        """Match image a onto image b: a Matches.

        a and b are numpy images (see the module docstring); valid and
        valid_b are their (rows, cols) validity masks. certainty keeps
        the matches of at least that certainty (threshold is an alias;
        0 keeps all), num samples that many matches by certainty (0
        keeps all), window the matches whose shift lies within that many
        cells, max_cycle drops the matches whose cycle error exceeds it
        in cells, and tile, overlap, seed and dedup_radius are the run
        options of the C API."""
        if certainty is None:
            certainty = threshold
        if certainty is None:
            certainty = 0.0
        opts = _MatchOptions()
        _lib.matchcl_match_options_default(ctypes.byref(opts))
        opts.tile = int(tile)
        opts.overlap = int(overlap)
        opts.certainty = float(certainty)
        opts.num = int(num)
        opts.seed = int(seed)
        opts.max_cycle = float(max_cycle)
        opts.window = int(window)
        opts.dedup_radius = int(dedup_radius)
        return self._run(a, b, valid, valid_b, opts, dense=False)

    def search(self, a, b, valid=None, valid_b=None, stride=0,
               keep_score=0.0, certainty=None, threshold=None, num=0, seed=0,
               max_cycle=0.0, window=0, dedup_radius=0):
        """Search image a inside image b: a Matches whose (x2, y2) are
        in b's whole-image cells.

        a (the query) must be no larger than b (the reference) on both
        sides: a window of a's size slides over b, every window is
        matched as match() matches two images of one size, the windows
        scoring at least keep_score of the best window's are kept, and
        their matches merge -- the duplicates of the neighbouring
        windows merged at dedup_radius cells (0: the default, 2;
        negative keeps every match). stride is the window step (0: a's
        own size, the windows covering b without overlap); keep_score
        keeps the windows scoring at least that fraction of the best
        one (0: the default, 0.5). certainty, num, seed, max_cycle and
        window are match()'s run options of one window (window= compares
        the whole-image shift, which includes the window's own offset:
        give it only when you know roughly where a sits in b). tile= and
        overlap= do not apply: the window is the tile. A matcher keeps
        its first run's geometry, and the window size is the query's:
        load the matcher again for another query size."""
        if certainty is None:
            certainty = threshold
        if certainty is None:
            certainty = 0.0
        opts = _SearchOptions()
        _lib.matchcl_search_options_default(ctypes.byref(opts))
        opts.match.certainty = float(certainty)
        opts.match.num = int(num)
        opts.match.seed = int(seed)
        opts.match.max_cycle = float(max_cycle)
        opts.match.window = int(window)
        opts.match.dedup_radius = int(dedup_radius)
        opts.stride = int(stride)
        opts.keep_score = float(keep_score)
        ia = _ImageRef(a, valid)
        ib = _ImageRef(b, valid_b)
        err = _errbuf()
        try:
            out = ctypes.POINTER(_Matches)()
            rc = _lib.matchcl_search(
                self._m, ctypes.byref(ia.img), ctypes.byref(ib.img),
                ctypes.byref(opts), ctypes.byref(out), err,
                ctypes.sizeof(err))
            _check(rc, err)
            return Matches(out)
        finally:
            ia.close()
            ib.close()

    def dense(self, a, b, valid=None, valid_b=None, tile=1024, overlap=0,
              max_cycle=0.0, window=0):
        """Dense-match image a onto image b: a Field (the Roma family
        only; another matcher raises Error)."""
        opts = _MatchOptions()
        _lib.matchcl_match_options_default(ctypes.byref(opts))
        opts.tile = int(tile)
        opts.overlap = int(overlap)
        opts.max_cycle = float(max_cycle)
        opts.window = int(window)
        return self._run(a, b, valid, valid_b, opts, dense=True)

    def match_dense(self, a, b, valid=None, valid_b=None, tile=1024,
                    overlap=0, certainty=0.0, max_cycle=0.0, window=0,
                    dedup_radius=0):
        """Match image a onto image b and give the run's raw dense field
        in one device pass: a (Matches, Field or None) pair. The run
        must be a single tile (overlap=0 and the images within tile=);
        a matcher that gives no dense field leaves the Field None. The
        field is the matcher's own output for the tile, not blended --
        see the C API."""
        ia = _ImageRef(a, valid)
        ib = _ImageRef(b, valid_b)
        opts = _MatchOptions()
        _lib.matchcl_match_options_default(ctypes.byref(opts))
        opts.tile = int(tile)
        opts.overlap = int(overlap)
        opts.certainty = float(certainty)
        opts.max_cycle = float(max_cycle)
        opts.window = int(window)
        opts.dedup_radius = int(dedup_radius)
        err = _errbuf()
        try:
            ms = ctypes.POINTER(_Matches)()
            f = ctypes.POINTER(_Field)()
            rc = _lib.matchcl_match_dense(
                self._m, ctypes.byref(ia.img), ctypes.byref(ib.img),
                ctypes.byref(opts), ctypes.byref(ms), ctypes.byref(f), err,
                ctypes.sizeof(err))
            _check(rc, err)
            return Matches(ms), (Field(f) if f else None)
        finally:
            ia.close()
            ib.close()

    def write_json(self, matches, path):
        """The matches as JSON."""
        err = _errbuf()
        rc = _lib.matchcl_write_json(matches._p, path.encode(), err,
                                     ctypes.sizeof(err))
        _check(rc, err)

    def write_npz(self, matches, path):
        """The matches as a NumPy archive."""
        err = _errbuf()
        rc = _lib.matchcl_write_npz(matches._p, path.encode(), err,
                                    ctypes.sizeof(err))
        _check(rc, err)

    def close(self):
        if getattr(self, "_m", None):
            _lib.matchcl_matcher_free(self._m)
            self._m = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---- weights and devices ---------------------------------------------------


class WeightInfo:
    """One weight file of a matcher: where it is, where a download gets
    it from and its digest ("" when never downloaded), its state
    ("missing", "present" or "optin") and its expected size in bytes."""

    def __init__(self, path, state, size, url="", sha256=""):
        self.path = path
        self.state = state
        self.size = size
        self.url = url
        self.sha256 = sha256

    def __repr__(self):
        return "WeightInfo(%r, %r, %d)" % (self.path, self.state, self.size)


def weights_status(matcher=None):
    """The weight files of a matcher (its name: a list of WeightInfo),
    or of every matcher (a dict name -> list)."""
    names = [matcher] if matcher is not None else list(MATCHERS)
    out = {}
    for name in names:
        kind = _matcher_kind(name)
        n = _lib.matchcl_weights_count(kind)
        if n < 0:
            raise Error(n, "weights_count failed for <%s>" % name)
        infos = (_WeightsInfo * n)()
        err = _errbuf()
        rc = _lib.matchcl_weights_status(kind, infos, n)
        _check(rc, err)
        out[name] = [
            WeightInfo(infos[i].path.decode("utf-8", "replace"),
                       _WEIGHT_STATES[infos[i].state]
                       if 0 <= infos[i].state < len(_WEIGHT_STATES)
                       else str(infos[i].state),
                       infos[i].size,
                       infos[i].url.decode("utf-8", "replace"),
                       infos[i].sha256.decode("utf-8", "replace"))
            for i in range(n)
        ]
    return out[matcher] if matcher is not None else out


def fetch(matcher=None, offline=False):
    """Download the missing weight files a matcher's licence allows
    (never the opt-in ones): MATCHCL_OK, or raises Error with
    MATCHCL_EOFFLINE (offline and something missing), MATCHCL_EOPTIN
    (the opt-in weights are missing; the message says where to put
    them) or another code. Without a name, every matcher."""
    names = [matcher] if matcher is not None else list(MATCHERS)
    for name in names:
        err = _errbuf(1024)
        rc = _lib.matchcl_weights_fetch(_matcher_kind(name), int(bool(offline)))
        if rc != OK:
            raise Error(rc, _msg(err) if err.value else "fetch failed")
    return OK


def download(url, path, size=0, sha256=None):
    """Download url to path: a partial file is resumed, progress goes
    to stderr, the size is checked when non-zero and the sha256 when
    given (None: no check). The addon runs with this, its checkpoint=
    and weights_dir= options resolving the files themselves and taking
    the url, size and sha256 of the standard ones from
    weights_status(). Raises Error on a download that fails, a wrong
    size or a digest mismatch."""
    err = _errbuf(1024)
    rc = _lib.matchcl_download(
        url.encode() if isinstance(url, str) else url,
        path.encode() if isinstance(path, str) else path, size,
        sha256.encode() if isinstance(sha256, str) else sha256, err,
        ctypes.sizeof(err))
    if rc != OK:
        raise Error(rc, _msg(err) if err.value else "download failed")
    return OK


def list_devices():
    """The OpenCL devices the runtime sees: a list of
    (name, platform, is_gpu)."""
    out = (_DeviceInfo * 64)()
    err = _errbuf()
    n = _lib.matchcl_list_devices(out, 64, err, ctypes.sizeof(err))
    if n < 0:
        raise Error(n, _msg(err))
    return [(out[i].name.decode("utf-8", "replace"),
             out[i].platform.decode("utf-8", "replace"),
             bool(out[i].is_gpu))
            for i in range(n)]


def models_dir():
    """The central weights folder: $MATCHCL_MODELS when set, else
    $HOME/models."""
    buf = ctypes.create_string_buffer(4096)
    _lib.matchcl_default_models_dir(buf, ctypes.sizeof(buf))
    return buf.value.decode("utf-8", "replace")