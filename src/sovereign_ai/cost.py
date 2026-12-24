# SPDX-License-Identifier: Apache-2.0
"""Cost model: a self-hosted model against a hosted API, and the volume where they cross.

A hosted API charges per token, so its monthly cost is a straight line through zero. A machine you run costs
the same whether it is busy or idle, so its cost is a staircase: flat until the machine is full, then a step
when a second one is needed. Self-hosting wins when the volume is high enough to fill the machine and the
task is one a small model does well enough.

Everything here is arithmetic on stated inputs. The throughput should come from a load test of your model on
your hardware (``sovai loadtest``), the prices from the provider's current price list and your own invoices.

    monthly API cost          = requests x (input tokens x input price + output tokens x output price)
    machine cost per month    = rented: hourly price x hours
                                owned:  purchase price / lifetime months + power x electricity price x hours
    capacity per machine      = requests per second at the load you are willing to run x seconds x utilisation
    self-hosted monthly cost  = machines needed x machine cost + fixed monthly overhead (engineering, monitoring)
    crossover                 = the lowest volume at which the API costs at least as much as self-hosting
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

HOURS_PER_MONTH = 730.0

# Hosted API list prices, USD per million tokens (input, output), standard tier. Checked against
# https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-24. Prices change: pass your own.
API_PRICES = {
    'claude-haiku-5-5': (0.10, 0.50),       # prompts up to 100,000 tokens
    'claude-sonnet-5-6': (2.00, 10.00),
    'claude-opus-5-6': (4.00, 20.00),
}
BATCH_DISCOUNT = 0.5                        # Batch API: 50% off input and output


@dataclass
class Workload:
    input_tokens: float = 900.0             # per request
    output_tokens: float = 180.0


@dataclass
class ApiOption:
    name: str
    input_price: float                      # USD per million tokens
    output_price: float
    token_inflation: float = 1.0            # the same text can be more tokens on another tokenizer

    def cost_per_request(self, w: Workload) -> float:
        return self.token_inflation * (w.input_tokens * self.input_price + w.output_tokens * self.output_price) / 1e6

    def monthly(self, requests: float, w: Workload) -> float:
        return requests * self.cost_per_request(w)


@dataclass
class SelfHosted:
    name: str
    requests_per_second: float              # sustained, from a load test at an acceptable latency
    hourly_price: float | None = None       # rented machine, USD per hour
    purchase_price: float = 0.0             # owned machine
    lifetime_months: float = 36.0
    power_watts: float = 0.0
    electricity_price: float = 0.15         # USD per kWh
    fixed_monthly: float = 0.0              # engineering time, monitoring, storage: costs that do not scale with machines
    utilisation: float = 0.5                # share of the month the machine actually has work
    hours_per_month: float = HOURS_PER_MONTH

    def machine_monthly(self) -> float:
        if self.hourly_price is not None:
            return self.hourly_price * self.hours_per_month
        return self.purchase_price / self.lifetime_months + self.power_watts / 1000 * self.electricity_price * self.hours_per_month

    def capacity(self) -> float:
        """Requests one machine can serve in a month."""
        return self.requests_per_second * 3600 * self.hours_per_month * self.utilisation

    def machines(self, requests: float) -> int:
        return max(1, math.ceil(requests / self.capacity())) if self.capacity() > 0 else 0

    def monthly(self, requests: float) -> float:
        return self.machines(requests) * self.machine_monthly() + self.fixed_monthly

    def cost_per_request_at_capacity(self) -> float:
        return self.machine_monthly() / self.capacity() if self.capacity() else float('inf')


def crossover(api: ApiOption, hosted: SelfHosted, workload: Workload) -> float | None:
    """Lowest monthly request volume at which the API costs at least as much as self-hosting.

    ``None`` means there is no such volume: even a full machine costs more per request than the API, so
    adding machines never catches up.
    """
    per_request = api.cost_per_request(workload)
    if per_request <= 0 or hosted.capacity() <= 0:
        return None
    for machines in range(1, 10001):
        volume = (machines * hosted.machine_monthly() + hosted.fixed_monthly) / per_request
        if volume <= machines * hosted.capacity():          # this many machines can carry the break-even volume
            return volume
        if hosted.cost_per_request_at_capacity() >= per_request:
            return None
    return None


def compare(api: ApiOption, hosted: SelfHosted, workload: Workload, volumes: list[float]) -> dict:
    cross = crossover(api, hosted, workload)
    return {'api': asdict(api), 'self_hosted': asdict(hosted), 'workload': asdict(workload),
            'api_cost_per_request': api.cost_per_request(workload),
            'self_hosted_cost_per_request_at_capacity': hosted.cost_per_request_at_capacity(),
            'machine_monthly': hosted.machine_monthly(), 'capacity_requests_per_month': hosted.capacity(),
            'crossover_requests_per_month': cross,
            'crossover_requests_per_day': cross / 30.4 if cross else None,
            'curve': [{'requests': v, 'api': api.monthly(v, workload), 'self_hosted': hosted.monthly(v),
                       'machines': hosted.machines(v)} for v in volumes]}


def api_option(model: str, batch: bool = False, token_inflation: float = 1.0) -> ApiOption:
    if model not in API_PRICES:
        raise ValueError(f'No list price recorded for {model!r}; known: {sorted(API_PRICES)}. Pass prices explicitly.')
    scale = BATCH_DISCOUNT if batch else 1.0
    return ApiOption(model + (' (batch)' if batch else ''), API_PRICES[model][0] * scale, API_PRICES[model][1] * scale, token_inflation)
