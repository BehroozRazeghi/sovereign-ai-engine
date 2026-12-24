# SPDX-License-Identifier: Apache-2.0
import pytest

from sovereign_ai import cost, egress


def test_api_cost_per_request():
    api = cost.ApiOption('x', 2.0, 10.0)
    assert api.cost_per_request(cost.Workload(1000, 200)) == pytest.approx((1000 * 2 + 200 * 10) / 1e6)
    assert cost.api_option('claude-sonnet-5-6', batch=True).input_price == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cost.api_option('no-such-model')


def test_rented_and_owned_machines():
    rented = cost.SelfHosted('r', 2.0, hourly_price=1.0)
    assert rented.machine_monthly() == pytest.approx(730)
    assert rented.capacity() == pytest.approx(2 * 3600 * 730 * 0.5)
    owned = cost.SelfHosted('o', 2.0, purchase_price=3600, lifetime_months=36, power_watts=200, electricity_price=0.2)
    assert owned.machine_monthly() == pytest.approx(100 + 0.2 * 0.2 * 730)


def test_crossover_is_where_the_lines_meet():
    api, workload = cost.ApiOption('x', 2.0, 10.0), cost.Workload(1000, 200)         # $0.004 per request
    hosted = cost.SelfHosted('m', 1.0, hourly_price=1.0, utilisation=1.0)            # $730 a month, 2.6M requests
    cross = cost.crossover(api, hosted, workload)
    assert cross == pytest.approx(730 / 0.004)
    assert api.monthly(cross, workload) == pytest.approx(hosted.monthly(cross))
    assert hosted.monthly(cross * 0.5) > api.monthly(cross * 0.5, workload)
    assert hosted.monthly(cross * 2) < api.monthly(cross * 2, workload)


def test_fixed_overhead_moves_the_crossover_and_steps_add_machines():
    api, workload = cost.ApiOption('x', 2.0, 10.0), cost.Workload(1000, 200)
    small = cost.SelfHosted('m', 0.05, hourly_price=0.2, utilisation=1.0)             # 131,400 requests per machine-month, $146
    assert small.machines(131_400 * 2.5) == 3
    with_overhead = cost.SelfHosted('m', 0.05, hourly_price=0.2, utilisation=1.0, fixed_monthly=2000)
    assert cost.crossover(api, with_overhead, workload) > cost.crossover(api, small, workload)
    cross = cost.crossover(api, with_overhead, workload)
    assert with_overhead.machines(cross) > 1                                           # the break-even volume needs several machines
    assert api.monthly(cross, workload) == pytest.approx(with_overhead.monthly(cross))


def test_no_crossover_when_the_api_is_cheaper_per_request():
    cheap = cost.ApiOption('cheap', 0.1, 0.5)
    slow = cost.SelfHosted('cpu', 0.2, hourly_price=0.5)
    assert cost.crossover(cheap, slow, cost.Workload(900, 180)) is None
    report = cost.compare(cheap, slow, cost.Workload(900, 180), [0, 1000])
    assert report['crossover_requests_per_month'] is None and len(report['curve']) == 2


def fake_resolver(mapping):
    def resolve(host, port):
        if host not in mapping:
            raise OSError('unknown host')
        return [(None, None, None, None, (address, port)) for address in mapping[host]]
    return resolve


def test_classify_scopes():
    resolver = fake_resolver({'localhost': ['127.0.0.1', '::1'], 'llama': ['172.18.0.3'], 'api.example.com': ['93.184.216.34'],
                              'mixed': ['10.0.0.2', '8.8.8.8']})
    assert egress.classify('http://localhost:8080/v1', resolver)['local']
    assert egress.classify('http://llama:8080/v1', resolver)['scopes'] == ['private']
    assert not egress.classify('https://api.example.com/v1', resolver)['local']
    assert not egress.classify('http://mixed/v1', resolver)['local']                   # one public address is enough to fail
    assert egress.classify('http://nowhere.invalid/v1', resolver)['scopes'] == ['unresolved']


def test_require_local():
    resolver = fake_resolver({'api.example.com': ['93.184.216.34'], 'box': ['192.168.1.20']})
    assert egress.require_local('http://box:8000/v1', resolver=resolver)['local']
    with pytest.raises(egress.SovereigntyError, match='outside this machine'):
        egress.require_local('https://api.example.com/v1', resolver=resolver)


def test_offline_env():
    flags = egress.offline_env({'HF_HUB_OFFLINE': '1', 'DO_NOT_TRACK': '0'})
    assert flags['HF_HUB_OFFLINE'] and not flags['DO_NOT_TRACK'] and not flags['VLLM_NO_USAGE_STATS']
