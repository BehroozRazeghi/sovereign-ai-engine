# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from sovereign_ai import cli, export


def test_manifest_records_and_verifies(tmp_path):
    (tmp_path / 'model-f16.gguf').write_bytes(b'sixteen bit weights')
    (tmp_path / 'model-q4_k_m.gguf').write_bytes(b'four bit weights')
    export.record(tmp_path, 'model-f16.gguf', {'step': 'convert', 'precision': 'F16'})
    entry = export.record(tmp_path, 'model-q4_k_m.gguf', {'step': 'quantize', 'source': 'model-f16.gguf', 'precision': 'Q4_K_M'})
    assert entry['bytes'] == 16 and len(entry['sha256']) == 64
    assert all(row['ok'] for row in export.verify(tmp_path))
    (tmp_path / 'model-q4_k_m.gguf').write_bytes(b'tampered weights')
    rows = {row['file']: row for row in export.verify(tmp_path)}
    assert rows['model-f16.gguf']['ok'] and not rows['model-q4_k_m.gguf']['ok']
    (tmp_path / 'model-f16.gguf').unlink()
    assert not {row['file']: row for row in export.verify(tmp_path)}['model-f16.gguf']['present']


def test_missing_llama_cpp_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv('LLAMA_CPP_DIR', raising=False)
    monkeypatch.delenv('LLAMA_QUANTIZE', raising=False)
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(RuntimeError, match='LLAMA_CPP_DIR'):
        export.to_gguf(tmp_path, tmp_path)
    with pytest.raises(RuntimeError, match='llama-quantize'):
        export.quantize(tmp_path / 'model-f16.gguf', 'Q4_K_M')


def test_cli_cost(capsys):
    assert cli.main(['cost', '--rps', '5', '--hourly', '1.0', '--api-model', 'claude-sonnet-5-6']) == 0
    out = capsys.readouterr().out
    assert '$730 per machine-month' in out and 'crossover: 202,778 requests/month' in out
    assert cli.main(['cost', '--rps', '0.2', '--hourly', '0.5', '--input-price', '0.1', '--output-price', '0.5']) == 0
    assert 'never' in capsys.readouterr().out


def test_cli_verify_and_data(tmp_path, billsum_csv, capsys):
    (tmp_path / 'm.gguf').write_bytes(b'weights')
    export.record(tmp_path, 'm.gguf', {'step': 'convert'})
    assert cli.main(['verify', str(tmp_path)]) == 0
    (tmp_path / 'm.gguf').write_bytes(b'changed')
    assert cli.main(['verify', str(tmp_path)]) == 1
    assert cli.main(['data', '--data', str(billsum_csv), '--n', '5']) == 0
    assert 'billsum test: 5 records' in capsys.readouterr().out


def test_cli_summarize_eval_loadtest_and_doctor(upstream, billsum_csv, tmp_path, capsys, monkeypatch):
    bill = tmp_path / 'bill.txt'
    bill.write_text('This Act funds rural libraries with broadband grants.')
    assert cli.main(['summarize', str(bill), '--url', upstream.url]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip().startswith('Bill text:') and 'tokens/s' in captured.err
    out = tmp_path / 'eval.json'
    assert cli.main(['eval', '--url', upstream.url, '--data', str(billsum_csv), '--n', '4', '--out', str(out)]) == 0
    assert json.loads(out.read_text())['n'] == 4 and 'ROUGE-L' in capsys.readouterr().out
    assert cli.main(['loadtest', '--url', upstream.url, '--data', str(billsum_csv), '--concurrency', '1', '2', '--requests', '4', '--max-tokens', '4']) == 0
    assert 'TTFT p95' in capsys.readouterr().out
    for name, value in {'HF_HUB_OFFLINE': '1'}.items():
        monkeypatch.setenv(name, value)
    assert cli.main(['doctor', '--upstream', upstream.url]) == 0
    report = capsys.readouterr().out
    assert '[ok] upstream' in report and '[ok] HF_HUB_OFFLINE=1 is set' in report and '[note] VLLM_NO_USAGE_STATS=1 is not set' in report
    assert cli.main(['doctor', '--upstream', 'https://93.184.216.34/v1']) == 1
    assert cli.main(['summarize', str(bill), '--url', 'http://127.0.0.1:9/v1']) == 1
