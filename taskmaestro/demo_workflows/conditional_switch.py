"""Demo: a multi-way branch with ``SwitchTask``, ``on()``/``otherwise()`` and ``first_of``.

The shipping method is chosen from the parcel; only the matching branch runs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from taskmaestro import ExecutionContext, SwitchTask, Task, Workflow, first_of

ShippingMethod = Literal["express", "freight", "standard"]


class ParcelInput(BaseModel):
    parcel_id: str
    weight_kg: float
    priority: bool = False
    destination: str


class Parcel(BaseModel):
    parcel_id: str
    weight_kg: float
    priority: bool
    destination: str


class Shipment(BaseModel):
    parcel_id: str
    carrier: str
    days: int
    cost: float


class LabelInput(BaseModel):
    parcel: Parcel
    shipment: Shipment


class ShippingLabel(BaseModel):
    text: str


class LoadParcel(Task[ParcelInput, Parcel]):
    name = "load_parcel"

    def run(self, input: ParcelInput, ctx: ExecutionContext) -> Parcel:
        return Parcel(**input.model_dump())


class ChooseShipping(SwitchTask[Parcel, ShippingMethod]):
    """Returns the label of the branch to run."""

    def decide(self, input: Parcel, ctx: ExecutionContext) -> ShippingMethod:
        if input.weight_kg > 100:
            return "freight"
        if input.priority:
            return "express"
        return "standard"


class ExpressShipping(Task[Parcel, Shipment]):
    def run(self, input: Parcel, ctx: ExecutionContext) -> Shipment:
        return Shipment(parcel_id=input.parcel_id, carrier="AirFast", days=1, cost=49.0)


class FreightShipping(Task[Parcel, Shipment]):
    def run(self, input: Parcel, ctx: ExecutionContext) -> Shipment:
        cost = 2.5 * input.weight_kg
        return Shipment(parcel_id=input.parcel_id, carrier="HeavyHaul", days=7, cost=cost)


class StandardShipping(Task[Parcel, Shipment]):
    def run(self, input: Parcel, ctx: ExecutionContext) -> Shipment:
        return Shipment(parcel_id=input.parcel_id, carrier="PostNord", days=3, cost=9.0)


class PrintLabel(Task[LabelInput, ShippingLabel]):
    def run(self, input: LabelInput, ctx: ExecutionContext) -> ShippingLabel:
        shipment = input.shipment
        return ShippingLabel(
            text=(
                f"{input.parcel.parcel_id} -> {input.parcel.destination} via "
                f"{shipment.carrier} ({shipment.days} days, {shipment.cost:.2f} EUR)"
            )
        )


def _build() -> Workflow:
    builder = Workflow.builder(
        "demo_conditional_switch",
        description="Route a parcel to a shipping method with a multi-way switch.",
    )
    parcel = builder.task(
        LoadParcel, config_fields=["parcel_id", "weight_kg", "priority", "destination"]
    )
    method = builder.task(ChooseShipping, depends_on=parcel)
    express = builder.task(ExpressShipping, depends_on=parcel, when=method.on("express"))
    freight = builder.task(FreightShipping, depends_on=parcel, when=method.on("freight"))
    standard = builder.task(StandardShipping, depends_on=parcel, when=method.otherwise())
    builder.task(PrintLabel, parcel=parcel, shipment=first_of(express, freight, standard))
    return builder.build()


workflow = _build()
