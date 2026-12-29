"""实验文件 v1。类型由本地字段契约决定，文件只允许指定已知的预约子类。"""

import json
from dataclasses import fields, is_dataclass
from enum import StrEnum
from functools import cache
from hashlib import sha256
from types import UnionType
from typing import Literal, TypeAliasType, get_args, get_origin, get_type_hints

from ..simulation.model import Event, ReservationDecision, Snapshot, ReservationSnapshot


class PersistenceError(ValueError):
    """文件格式、身份或保存条件冲突。"""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


@cache
def _schema(cls):
    hints = get_type_hints(cls)
    return {f.name: hints[f.name] for f in fields(cls) if f.init}


def _encode(value):
    if is_dataclass(value):
        cls = type(value)
        return {"$type": cls.__name__, **{
            k: _encode(getattr(value, k)) for k in _schema(cls)
        }}
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value


def _decode(value, cls):
    if isinstance(cls, TypeAliasType):
        return _decode(value, cls.__value__)
    args = get_args(cls)
    if get_origin(cls) is UnionType:
        for option in args:
            if option is type(value):
                return _decode(value, option)
        if value is not None:
            for option in args:
                if option is not type(None):
                    return _decode(value, option)
    elif get_origin(cls) is Literal:
        if value in args:
            return value
    elif get_origin(cls) is tuple:
        if isinstance(value, list):
            if args[-1] is Ellipsis:
                return tuple(_decode(v, args[0]) for v in value)
            return tuple(_decode(v, t) for v, t in zip(value, args, strict=True))
    elif is_dataclass(cls) and isinstance(value, dict):
        tag = value.get("$type")
        if cls is Event and tag == "ReservationDecision":
            cls = ReservationDecision
        if cls is Snapshot and tag == "ReservationSnapshot":
            cls = ReservationSnapshot
        schema = _schema(cls)
        if tag != cls.__name__ or set(value) != set(schema) | {"$type"}:
            raise PersistenceError(f"{cls.__name__} 类型或字段不匹配")
        return cls(**{k: _decode(value[k], t) for k, t in schema.items()})
    elif isinstance(cls, type) and issubclass(cls, StrEnum):
        return cls(value)
    elif type(value) is cls:
        return value
    raise PersistenceError(f"字段类型错误，预期 {cls}")


def pack(kind, value):
    kind_bytes = canonical(kind)
    payload_bytes = canonical(_encode(value))
    body = b'{"format":"seat-sim-experiment","kind":' + kind_bytes + b',"payload":' + payload_bytes + b',"schema_version":1}'
    sha = digest(body).encode("ascii")
    return b'{"format":"seat-sim-experiment","kind":' + kind_bytes + b',"payload":' + payload_bytes + b',"payload_sha256":"' + sha + b'","schema_version":1}'


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise PersistenceError("JSON 键重复")
    return result


def unpack(raw, kind, cls):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        if not isinstance(obj, dict) or set(obj) != {
            "format", "schema_version", "kind", "payload", "payload_sha256"
        }:
            raise PersistenceError("文件字段不匹配")
        if type(obj["schema_version"]) is not int or obj["schema_version"] != 1:
            raise PersistenceError("不支持的 schema_version")
        if obj["kind"] != kind or obj["format"] != "seat-sim-experiment":
            raise PersistenceError("文件类型不匹配")
        # 快速路径：直接校验解码后的规范化字节与原文是否逐字节一致（等价覆盖 SHA-256、规范化与无损还原）
        result = _decode(obj["payload"], cls)
        if pack(kind, result) != raw:
            sha = obj.pop("payload_sha256")
            if sha != digest(canonical(obj)):
                raise PersistenceError("SHA-256 不匹配")
            raise PersistenceError("文件内容未规范化或无法无损还原")
        return result
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise PersistenceError(f"{kind} JSON 校验失败，{exc}") from exc
