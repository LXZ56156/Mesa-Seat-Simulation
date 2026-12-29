"""P0 单座位状态。变更返回新记录，由自习室统一提交。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum


class SeatState(StrEnum):
    FREE = "FREE"
    OCCUPIED = "OCCUPIED"
    HELD = "HELD"
    RESERVED = "RESERVED"


type Identifier = int | str


def _check_id(value: object) -> None:
    if type(value) is not int and not (isinstance(value, str) and value.strip()):
        raise ValueError("编号必须是整数或非空字符串")


@dataclass(frozen=True, slots=True)
class Seat:
    seat_id: Identifier
    row: int
    column: int
    state: SeatState = SeatState.FREE
    student_id: Identifier | None = None

    def __post_init__(self) -> None:
        _check_id(self.seat_id)
        if type(self.row) is not int or type(self.column) is not int:
            raise ValueError("座位行列必须是整数")
        if not isinstance(self.state, SeatState):
            raise ValueError("无效的 P0 座位状态")
        if self.is_available:
            if self.student_id is not None:
                raise ValueError("空闲座位不能关联学生")
        else:
            _check_id(self.student_id)

    @property
    def is_available(self) -> bool:
        return self.state is SeatState.FREE

    def occupy(self, student_id: Identifier) -> Seat:
        if not self.is_available:
            raise ValueError("只能分配空闲座位")
        return replace(self, state=SeatState.OCCUPIED, student_id=student_id)

    def _require_owner(self, student_id: Identifier, expected: SeatState) -> None:
        _check_id(student_id)
        if self.state is not expected or student_id != self.student_id:
            raise ValueError("座位状态或学生归属不符合操作要求")

    def reserve(self, student_id: Identifier) -> Seat:
        if not self.is_available:
            raise ValueError("只能预约空闲座位")
        return replace(self, state=SeatState.RESERVED, student_id=student_id)

    def check_in(self, student_id: Identifier) -> Seat:
        self._require_owner(student_id, SeatState.RESERVED)
        return replace(self, state=SeatState.OCCUPIED)

    def cancel_reservation(self, student_id: Identifier) -> Seat:
        self._require_owner(student_id, SeatState.RESERVED)
        return replace(self, state=SeatState.FREE, student_id=None)

    def hold(self, student_id: Identifier) -> Seat:
        self._require_owner(student_id, SeatState.OCCUPIED)
        return replace(self, state=SeatState.HELD)

    def resume(self, student_id: Identifier) -> Seat:
        self._require_owner(student_id, SeatState.HELD)
        return replace(self, state=SeatState.OCCUPIED)

    def release(self, student_id: Identifier) -> Seat:
        # P0 暂离时暂停学习且不超时释放，只有实际在座者能完成学习。
        self._require_owner(student_id, SeatState.OCCUPIED)
        return replace(self, state=SeatState.FREE, student_id=None)

    def expire_hold(self, student_id: Identifier) -> Seat:
        self._require_owner(student_id, SeatState.HELD)
        return replace(self, state=SeatState.FREE, student_id=None)
