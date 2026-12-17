"""
Data schemas for structured AI vision telemetry.
"""
from typing import Literal
from pydantic import BaseModel, Field

class IntersectionMetrics(BaseModel):
    traffic_light_state: Literal["RED", "GREEN", "YELLOW", "UNKNOWN"] = Field(
        description="The current state of the main vehicular traffic signal facing the primary crossing approach."
    )
    vehicle_count: int = Field(
        description="Total number of visible vehicles (cars, buses, taxis, trucks, bikes) inside or approaching the intersection."
    )
    pedestrian_density: Literal["EMPTY", "LOW", "MODERATE", "HEAVY", "SURGE_SCRAMBLE"] = Field(
        description="Overall crowd density on the scramble zebra crossings. 'SURGE_SCRAMBLE' means all-walk pedestrian green phase is active with massive crowd movement."
    )
    estimated_pedestrians_crossing: int = Field(
        description="Approximate count of active pedestrians currently crossing on the zebra pavement (0 if vehicles have right-of-way)."
    )
    traffic_flow_status: Literal["CLEAR", "FLOWING", "SLOW_CONGESTION", "GRIDLOCK"] = Field(
        description="Vehicular movement status."
    )
    weather_or_lighting: str = Field(
        description="Brief description of visual conditions (e.g. Daytime Clear, Night Illuminated, Rain/Umbrellas)."
    )
    anomaly_or_incident: bool = Field(
        description="True if an accident, stalled vehicle, emergency vehicle with flashers, or safety disruption is spotted."
    )
    brief_observation: str = Field(
        description="One concise sentence summarizing the current action in the intersection."
    )
