from typing import Protocol

import numpy as np

from ..common.data_types import Detection, StateEstimate


class ObjectTracking(Protocol):
    def update(
        self, pose: StateEstimate, detections: tuple[Detection, ...],
    ) -> tuple[tuple[np.ndarray, ...], np.ndarray | None]: ...
