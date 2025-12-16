from typing import Optional
from sqlmodel import SQLModel, Field
from datetime import datetime
# app/models.py (append)
from typing import Optional
from sqlmodel import SQLModel, Field
from datetime import datetime

class Prediction(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    telematics_id: Optional[int] = None  # FK if you want later
    vehicle_id: str
    predicted_class: int
    probability: float
    risk_level: str
    explanation: Optional[str] = None   # JSON string with SHAP contributors etc.
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Telematics(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    vehicle_id: str
    timestamp: datetime
    speed: Optional[float] = None
    rpm: Optional[float] = None
    coolant_temp: Optional[float] = None
    vibration: Optional[float] = None
    engine_load: Optional[float] = None
    fuel_level: Optional[float] = None
    error_codes: Optional[str] = None # comma-separated codes