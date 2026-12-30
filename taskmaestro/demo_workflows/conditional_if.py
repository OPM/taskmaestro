"""Demo: an if/else branch with ``ConditionTask`` and ``first_of``.

Large orders go to manual review, the rest are approved automatically. Exactly
one branch runs; ``first_of`` joins them again.

                          ┌─ true ── ManualReview ─┐
    LoadOrder ── IsLarge ◇┤                        ├─ first_of ── Finalize
                          └─ false ─ AutoApprove ──┘
"""

from __future__ import annotations

from pydantic import BaseModel

from taskmaestro import ConditionTask, ExecutionContext, Task, Workflow, first_of

REVIEW_THRESHOLD = 10_000.0


class OrderInput(BaseModel):
    order_id: str
    customer: str
    amount: float


class Order(BaseModel):
    order_id: str
    customer: str
    amount: float


class Decision(BaseModel):
    order_id: str
    approved: bool
    reviewer: str


class FinalizeInput(BaseModel):
    order: Order
    decision: Decision


class Receipt(BaseModel):
    order_id: str
    status: str
    reviewer: str


class LoadOrder(Task[OrderInput, Order]):
    name = "load_order"

    def run(self, input: OrderInput, ctx: ExecutionContext) -> Order:
        return Order(**input.model_dump())


class IsLargeOrder(ConditionTask[Order]):
    """True when the order needs a manual review."""

    def decide(self, input: Order, ctx: ExecutionContext) -> bool:
        return input.amount >= REVIEW_THRESHOLD


class ManualReview(Task[Order, Decision]):
    def run(self, input: Order, ctx: ExecutionContext) -> Decision:
        return Decision(order_id=input.order_id, approved=True, reviewer="finance-team")


class AutoApprove(Task[Order, Decision]):
    def run(self, input: Order, ctx: ExecutionContext) -> Decision:
        return Decision(order_id=input.order_id, approved=True, reviewer="auto")


class Finalize(Task[FinalizeInput, Receipt]):
    def run(self, input: FinalizeInput, ctx: ExecutionContext) -> Receipt:
        status = "approved" if input.decision.approved else "rejected"
        return Receipt(
            order_id=input.order.order_id, status=status, reviewer=input.decision.reviewer
        )


def _build() -> Workflow:
    builder = Workflow.builder(
        "demo_conditional_if",
        description="Review an order only when its amount is large (if/else branching).",
    )
    order = builder.task(LoadOrder, config_fields=["order_id", "customer", "amount"])
    is_large = builder.task(IsLargeOrder, depends_on=order)
    manual = builder.task(ManualReview, depends_on=order, when=is_large.if_true())
    auto = builder.task(AutoApprove, depends_on=order, when=is_large.if_false())
    builder.task(Finalize, order=order, decision=first_of(manual, auto))
    return builder.build()


# Entry points resolve objects, not factories.
workflow = _build()
