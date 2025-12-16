from sqlmodel import Session, select
from app.db import engine
from app.models import Prediction
with Session(engine) as s:
    rows = s.exec(select(Prediction).order_by(Prediction.created_at.desc()).limit(5)).all()
    for r in rows:
        print(r.id, r.vehicle_id, r.predicted_class, r.probability, r.risk_level, r.explanation)
