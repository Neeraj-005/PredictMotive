from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel
from typing import Optional, List, Dict
from datetime import datetime

class FeatureContribution(BaseModel):
    feature: str
    value: float

class PredictionOut(BaseModel):
    id: int
    telematics_id: Optional[int]
    vehicle_id: str
    predicted_class: int
    probability: float
    risk_level: str
    explanation: Optional[List[FeatureContribution]] = None   # parsed list of contributors
    created_at: datetime

class TelematicsIn(BaseModel):
    vehicle_id: str
    timestamp: datetime
    speed: Optional[float] = None
    rpm: Optional[float] = None
    coolant_temp: Optional[float] = None
    vibration: Optional[float] = None
    engine_load: Optional[float] = None
    fuel_level: Optional[float] = None
    error_codes: Optional[str] = None


class TelematicsOut(TelematicsIn):
    id: int