# agents/manager.py
import asyncio
from .bus import EVENT_QUEUE
from .monitor import MonitoringAgent
from .prediction_agent import PredictionAgent
from .explainer_agent import ExplainerAgent
from .service_agent import ServicePlanningAgent
from .oem_agent import OEMInsightsAgent
from .ueba_agent import UEBAAgent

AGENT_TASKS = []

async def start_agents():
    # instantiate
    monitors = [MonitoringAgent()]
    predictors = [PredictionAgent()]
    explainers = [ExplainerAgent()]
    planners = [ServicePlanningAgent()]
    oem = [OEMInsightsAgent()]
    uebas = [UEBAAgent()]

    # create tasks
    tasks = []
    for a in monitors + predictors + explainers + planners + oem + uebas:
        tasks.append(asyncio.create_task(a.run()))
    # store tasks so we can cancel later
    global AGENT_TASKS
    AGENT_TASKS = tasks

async def stop_agents():
    global AGENT_TASKS
    for t in AGENT_TASKS:
        t.cancel()
    AGENT_TASKS = []
