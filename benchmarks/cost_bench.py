# SPDX-License-Identifier: Apache-2.0
"""Volume crossover: at what request volume a self-hosted model costs less than a hosted API.

    python benchmarks/cost_bench.py --serving results/serving.json --quality results/quality.json --out results/cost.json

Inputs that are measured: tokens per request (from the quality run) and requests per second (from the load
test). Inputs that are assumptions: what the machine costs per hour and how much of the month it has work.
Every assumption is written into the result file next to the number it produces.

Two machines are costed. "measured" is the machine the load test ran on, with the model that was tested.
"gpu_assumed" is a rented GPU serving a 2 to 4 billion parameter model with vLLM: its price is a quoted
rental rate, its throughput is a placeholder until you load-test your own (pass --gpu-rps).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import environment, write

from sovereign_ai import cost


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--serving', default='results/serving.json')
    ap.add_argument('--quality', default='results/quality.json')
    ap.add_argument('--out', default='results/cost.json')
    ap.add_argument('--system', default='lora_r16', help='system in the quality file whose token counts define the workload')
    ap.add_argument('--cpu-hourly', type=float, default=0.08, help='assumed price of the load-tested machine, USD per hour')
    ap.add_argument('--gpu-hourly', type=float, default=1.00, help='assumed GPU rental price, USD per hour')
    ap.add_argument('--gpu-rps', type=float, default=8.0, help='assumed sustained requests per second on the GPU')
    ap.add_argument('--utilisation', type=float, default=0.5)
    ap.add_argument('--latency-budget', type=float, default=None, help='only count load-test runs whose P95 latency is under this many seconds')
    args = ap.parse_args()

    system = json.loads(Path(args.quality).read_text())['sets']['us']['systems'][args.system]
    workload = cost.Workload(system['prompt_tokens_mean'], system['completion_tokens_mean'])
    runs = json.loads(Path(args.serving).read_text())['runs']
    usable = [r for r in runs if not args.latency_budget or r['latency_s']['p95'] <= args.latency_budget]
    best = max(usable, key=lambda r: r['requests_per_second'])
    # the load test caps answers at max_tokens; scale to the workload's answer length by output tokens per second
    measured_rps = best['output_tokens_per_second'] / workload.output_tokens if best['completion_tokens_mean'] < workload.output_tokens else best['requests_per_second']

    machines = {
        'measured': {'machine': cost.SelfHosted('this CPU machine, 135M model', measured_rps, args.cpu_hourly, utilisation=args.utilisation),
                     'throughput': 'measured', 'price': 'assumed',
                     'basis': f"load test: {best['slots']} slots, {best['concurrency']} clients, {best['output_tokens_per_second']:.0f} output tokens/s"},
        'gpu_assumed': {'machine': cost.SelfHosted('one rented GPU, 2-4B model on vLLM', args.gpu_rps, args.gpu_hourly, utilisation=args.utilisation),
                        'throughput': 'assumed', 'price': 'assumed (quoted rental rate)', 'basis': 'placeholder until load-tested on your GPU'},
    }
    result = {'environment': environment(), 'workload': {'input_tokens': workload.input_tokens, 'output_tokens': workload.output_tokens,
                                                         'source': f'{args.system} on the US test bills'},
              'api_prices_per_mtok': cost.API_PRICES, 'api_prices_checked': '2026-12-24', 'utilisation': args.utilisation, 'machines': {}}
    for key, entry in machines.items():
        machine = entry.pop('machine')
        block = {**entry, 'requests_per_second': machine.requests_per_second, 'hourly_price': machine.hourly_price,
                 'machine_monthly': machine.machine_monthly(), 'capacity_requests_per_month': machine.capacity(),
                 'cost_per_request_at_capacity': machine.cost_per_request_at_capacity(), 'apis': {}}
        for model in cost.API_PRICES:
            for batch in (False, True):
                api = cost.api_option(model, batch)
                cross = cost.crossover(api, machine, workload)
                top = cross * 3 if cross else machine.capacity() * 1.15
                block['apis'][api.name] = {'cost_per_request': api.cost_per_request(workload), 'crossover_requests_per_month': cross,
                                           'curve': cost.compare(api, machine, workload, [top * i / 40 for i in range(41)])['curve']}
        # sensitivity: how the crossover against each API moves with utilisation and with throughput
        block['sensitivity'] = {
            'utilisation': {str(u): {m: cost.crossover(cost.api_option(m), cost.SelfHosted('x', machine.requests_per_second, machine.hourly_price, utilisation=u), workload)
                                     for m in cost.API_PRICES} for u in (0.1, 0.25, 0.5, 0.75, 1.0)},
            'throughput_scale': {str(k): {m: cost.crossover(cost.api_option(m), cost.SelfHosted('x', machine.requests_per_second * k, machine.hourly_price,
                                                                                               utilisation=args.utilisation), workload)
                                          for m in cost.API_PRICES} for k in (0.25, 0.5, 1.0, 2.0, 4.0)}}
        result['machines'][key] = block
        print(f"{key}: {machine.requests_per_second:.2f} req/s at ${machine.hourly_price:.2f}/h -> ${machine.cost_per_request_at_capacity():.6f} per request when full")
        for name, api in block['apis'].items():
            cross = api['crossover_requests_per_month']
            print(f"   {name:<28} ${api['cost_per_request']:.6f}/request   crossover {'never' if cross is None else f'{cross:,.0f} requests/month'}")
    write(args.out, result)


if __name__ == '__main__':
    main()
