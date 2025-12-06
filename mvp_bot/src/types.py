from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple

class SafetyState(Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    ALERT = "ALERT"

@dataclass
class Detection:
    x1: int; y1: int; x2: int; y2: int
    cls: str; conf: float

    @property
    def center(self) -> Tuple[int,int]:
        return ( (self.x1+self.x2)//2, (self.y1+self.y2)//2 )

@dataclass
class Track:
    id: int
    cx: int; cy: int
    last_ts: float
    roi_time: float = 0.0   # накопичений час перебування центру bbox у ROI
