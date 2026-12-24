# SPDX-License-Identifier: Apache-2.0
"""Command line: ``sovai <command>``. Run ``sovai <command> -h`` for the options of each."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from . import __version__


def _decoding(args) -> dict:
    from .data import DEFAULT_DECODING
    return DEFAULT_DECODING if args.decoding is None else args.decoding


def _engine(args):
    from .engines import OpenAIEngine
    return OpenAIEngine(args.url, args.model, os.environ.get('SOVAI_KEY'))


def cmd_data(args) -> int:
    from . import data
    examples = data.load(args.task, args.split, args.data, n=args.n)
    words = sorted(len(e.source.split()) for e in examples)
    print(f'{args.task} {args.split}: {len(examples)} records, fingerprint {data.fingerprint(examples)}')
    print(f'document words: median {words[len(words) // 2]}, 90th percentile {words[int(len(words) * 0.9)]}')
    if args.show:
        e = examples[0]
        print(f'\n--- {e.id}\n{e.source[:600]}...\n--- reference\n{e.target[:600]}')
    return 0


def cmd_train(args) -> int:
    from .train import TrainConfig, train
    cfg = TrainConfig(model=args.model, out=args.out, task=args.task, data=args.data, method=args.method, rank=args.rank, alpha=args.alpha,
                      targets=args.targets, lr=args.lr, steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
                      schedule=args.schedule, max_source_tokens=args.max_source_tokens, max_target_tokens=args.max_target_tokens,
                      n_train=args.n_train, n_dev=args.n_dev, eval_every=args.eval_every, save_steps=args.save_steps or [],
                      seed=args.seed, threads=args.threads, backend=args.backend, resume=args.resume)
    summary = train(cfg)
    print(f"saved {args.out}: {summary['trainable_parameters'] / 1e6:.2f}M trainable parameters ({summary['trainable_share']:.2%}), "
          f"{summary['artifact_mb']:.1f} MB, {summary['train_seconds'] / 60:.1f} min, final dev loss {summary['final_dev_loss']}")
    return 0


def cmd_export(args) -> int:
    from . import export
    manifest = export.export(args.base, args.out, args.adapter, args.levels, args.name, args.keep_merged)
    if args.adapter and args.adapter_gguf:
        export.adapter_to_gguf(args.base, args.adapter, args.out)
        manifest = json.loads((Path(args.out) / 'manifest.json').read_text())
    for name, entry in manifest['files'].items():
        print(f"{name:<28} {entry['bytes'] / 1e6:8.1f} MB  sha256 {entry['sha256'][:16]}  {entry.get('precision', '')}")
    return 0


def cmd_verify(args) -> int:
    from . import export
    rows = export.verify(args.folder)
    for row in rows:
        print(f"{'ok      ' if row['ok'] else 'MISMATCH' if row['present'] else 'MISSING '} {row['file']}")
    return 0 if all(r['ok'] for r in rows) else 1


def _wait(processes: list) -> int:
    """Block until Ctrl-C or until a child exits, then stop everything."""
    stop = {'now': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    try:
        while not stop['now'] and all(p.process and p.process.poll() is None for p in processes):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    for p in processes:
        p.stop()
    return 0


def _server(args):
    from . import egress
    from .engines import LlamaCppServer, VllmServer
    if args.engine == 'vllm':
        lora = dict(item.split('=', 1) for item in args.lora or [])
        server = VllmServer(args.model_path, args.engine_port, args.log, host=args.engine_host, max_model_len=args.ctx, lora=lora or None,
                            served_name=args.name or 'default')
        server.env.update(egress.OFFLINE_ENV)
        return server
    return LlamaCppServer(args.model_path, args.engine_port, args.log, host=args.engine_host, parallel=args.parallel, ctx_per_slot=args.ctx,
                          threads=args.threads, gpu_layers=args.gpu_layers, lora=args.lora, alias=args.name or 'default',
                          cache_ram_mb=args.cache_ram)


def cmd_serve(args) -> int:
    server = _server(args).start()
    print(f'{args.engine} is serving {args.model_path} at {server.base_url}  (Ctrl-C to stop)')
    return _wait([server])


def _run_gateway(settings, host: str, port: int) -> None:
    import uvicorn
    from .gateway import create_app
    if not settings.api_keys and host not in ('127.0.0.1', 'localhost', '::1'):
        print('warning: no API keys set (SOVAI_API_KEYS) and the gateway is listening beyond localhost', file=sys.stderr)
    uvicorn.run(create_app(settings), host=host, port=port, log_level='warning')


def cmd_gateway(args) -> int:
    from .gateway import Settings
    settings = Settings.from_env(upstream=args.upstream, upstream_model=args.model, audit_log=args.audit_log, task=args.task,
                                 otlp_endpoint=args.otlp_endpoint, sovereign=False if args.allow_external else None)
    print(f'gateway on http://{args.host}:{args.port} -> {settings.upstream}  (sovereign mode {"on" if settings.sovereign else "off"})')
    _run_gateway(settings, args.host, args.port)
    return 0


def cmd_up(args) -> int:
    """Model server and gateway together: the one-command deployment for a single machine."""
    from .gateway import Settings
    # Turn SIGTERM (kill, systemctl stop, docker stop) into a normal exit, so the finally block runs and the
    # model server does not outlive the gateway. uvicorn hands the signal back to this handler after shutdown.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    server = _server(args)
    try:
        server.start()
        settings = Settings.from_env(upstream=server.base_url, upstream_model=args.name or 'default', audit_log=args.audit_log, task=args.task)
        print(f'{args.engine} at {server.base_url}; gateway and web UI at http://{args.host}:{args.port}  (Ctrl-C to stop)')
        _run_gateway(settings, args.host, args.port)
    finally:
        server.stop()
    return 0


def cmd_summarize(args) -> int:
    from . import data
    from .engines import EngineError
    text = sys.stdin.read() if args.file == '-' else Path(args.file).read_text(encoding='utf-8', errors='replace')
    engine, task = _engine(args), data.TASKS[args.task]
    try:
        source = engine.truncate(data.clean(text), args.max_source_tokens)
        result = engine.chat(task.messages(source), args.max_tokens or task.max_new_tokens, **_decoding(args))
    except EngineError as e:
        print(f'error: {e}', file=sys.stderr)
        return 1
    print(result.text)
    print(f'\n[{result.prompt_tokens} prompt tokens, {result.completion_tokens} generated, first token after {result.ttft_s:.2f} s, '
          f'{result.tokens_per_second:.1f} tokens/s, {result.total_s:.2f} s in total]', file=sys.stderr)
    return 0


def cmd_eval(args) -> int:
    from . import data, evaluate
    examples = data.load(args.task, args.split, args.data, n=args.n)
    shots = data.load(args.task, 'train', args.shot_data, n=args.shots) if args.shots else None
    rows = evaluate.generate(_engine(args), args.task, examples, args.cache, shots, args.max_source_tokens, concurrency=args.concurrency,
                             log=lambda m: print(m, file=sys.stderr), decoding=_decoding(args))
    summary = evaluate.score(args.task, examples, rows)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))
    if args.task == 'pubmedqa':
        print(f"n={summary['n']}  accuracy {summary['accuracy']:.3f}  macro-F1 {summary['macro_f1']:.3f}")
    else:
        print(f"n={summary['n']}  ROUGE-1 {summary['rouge1']:.3f}  ROUGE-2 {summary['rouge2']:.3f}  ROUGE-L {summary['rougeL']:.3f} "
              f"(95% CI {summary['rougeL_ci'][0]:.3f} to {summary['rougeL_ci'][1]:.3f})  words {summary['words']:.0f}")
    return 0


def cmd_loadtest(args) -> int:
    from . import data, loadgen
    # Every request gets a document no earlier request used, so the server's prompt cache cannot flatter the numbers.
    counts = [args.requests or max(8, 2 * c) for c in args.concurrency]
    examples = data.load(args.task, args.split, args.data, n=sum(counts))
    if len(examples) < sum(counts):
        print(f'note: only {len(examples)} documents for {sum(counts)} requests; documents repeat and cached prompts will make later rows look faster',
              file=sys.stderr)
    engine, task = _engine(args), data.TASKS[args.task]
    prompts = [task.messages(engine.truncate(e.source, args.max_source_tokens)) for e in examples]
    print(f"{'clients':>7} {'req/s':>7} {'out tok/s':>10} {'TTFT p50':>9} {'TTFT p95':>9} {'latency p50':>12} {'latency p95':>12}")
    runs, start = [], 0
    for concurrency, count in zip(args.concurrency, counts):
        batch = [prompts[(start + i) % len(prompts)] for i in range(count)]
        start += count
        stats = loadgen.run(engine, batch, concurrency, count, args.max_tokens, **_decoding(args))
        runs.append(stats)
        print(f"{concurrency:>7} {stats['requests_per_second']:>7.2f} {stats['output_tokens_per_second']:>10.1f} {stats['ttft_s']['p50']:>9.2f} "
              f"{stats['ttft_s']['p95']:>9.2f} {stats['latency_s']['p50']:>12.2f} {stats['latency_s']['p95']:>12.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps({'runs': runs}, indent=1))
    return 0


def cmd_cost(args) -> int:
    from . import cost
    workload = cost.Workload(args.input_tokens, args.output_tokens)
    hosted = cost.SelfHosted('self-hosted', args.rps, args.hourly, fixed_monthly=args.fixed_monthly, utilisation=args.utilisation)
    print(f'self-hosted: ${hosted.machine_monthly():,.0f} per machine-month, capacity {hosted.capacity():,.0f} requests/month at '
          f'{args.utilisation:.0%} utilisation, ${hosted.cost_per_request_at_capacity():.5f} per request when full')
    apis = [cost.ApiOption('custom', args.input_price, args.output_price)] if args.input_price is not None else \
        [cost.api_option(m, args.batch) for m in (args.api_model or cost.API_PRICES)]
    for api in apis:
        cross = cost.crossover(api, hosted, workload)
        where = 'never (the API is cheaper per request than a full machine)' if cross is None else \
            f'{cross:,.0f} requests/month ({cross / 30.4:,.0f} per day)'
        print(f'{api.name:<28} ${api.cost_per_request(workload):.5f} per request   crossover: {where}')
    return 0


def cmd_doctor(args) -> int:
    from . import egress, export
    from .engines import OpenAIEngine
    failed = False

    def line(ok, text: str, required: bool = True) -> None:
        nonlocal failed
        failed = failed or (required and not ok)
        print(f"[{'ok' if ok else 'FAIL' if required else 'note'}] {text}")

    info = egress.classify(args.upstream)
    line(info['local'], f"upstream {args.upstream} resolves to {', '.join(info['addresses']) or 'nothing'} ({', '.join(info['scopes'])})")
    engine = OpenAIEngine(args.upstream, timeout=5)
    up = engine.healthy()
    line(up, f"upstream answers ({', '.join(engine.models()) if up else 'not reachable'})", required=False)
    for name, on in egress.offline_env().items():
        line(on, f"{name}={egress.OFFLINE_ENV[name]} {'is set' if on else 'is not set'}", required=False)
    keys = [k for k in os.environ.get('SOVAI_API_KEYS', '').split(',') if k.strip()]
    line(bool(keys), f'{len(keys)} gateway API key(s) configured in SOVAI_API_KEYS', required=False)
    if os.environ.get('SOVAI_OTLP_ENDPOINT'):
        trace = egress.classify(os.environ['SOVAI_OTLP_ENDPOINT'])
        line(trace['local'], f"trace collector {trace['url']} is {'local' if trace['local'] else 'NOT local'}")
    if args.models:
        for row in export.verify(args.models):
            line(row['ok'], f"model file {row['file']} {'matches' if row['ok'] else 'does not match'} its manifest hash")
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='sovai', description='Fine-tune, quantize, serve and benchmark open-weight language models on your own hardware.')
    ap.add_argument('--version', action='version', version=__version__)
    sub = ap.add_subparsers(dest='command', required=True)

    def task_args(p, split='test'):
        p.add_argument('--task', default='billsum', choices=['billsum', 'pubmedqa'])
        p.add_argument('--data', default=None, help='local data file (csv / jsonl / json); default: the Hugging Face Hub')
        p.add_argument('--split', default=split)

    def client_args(p):
        p.add_argument('--url', default=os.environ.get('SOVAI_URL', 'http://127.0.0.1:8000/v1'), help='OpenAI-compatible endpoint (gateway or engine)')
        p.add_argument('--model', default='default')
        p.add_argument('--max-source-tokens', type=int, default=768)
        p.add_argument('--decoding', type=json.loads, default=None,
                       help='extra sampling fields as JSON; default: the DRY sampler of llama.cpp; for vLLM use {"repetition_penalty": 1.1}')

    def engine_args(p):
        p.add_argument('model_path', help='GGUF file (llama.cpp) or model folder / Hub id (vLLM)')
        p.add_argument('--engine', default='llama.cpp', choices=['llama.cpp', 'vllm'])
        p.add_argument('--engine-host', default='127.0.0.1')
        p.add_argument('--engine-port', type=int, default=8080)
        p.add_argument('--parallel', type=int, default=4, help='llama.cpp: request slots decoded together (continuous batching)')
        p.add_argument('--ctx', type=int, default=2048, help='context tokens per slot')
        p.add_argument('--threads', type=int, default=None)
        p.add_argument('--cache-ram', type=int, default=1024, help='llama.cpp: megabytes for the store of earlier prompts (its own default is 8192)')
        p.add_argument('--gpu-layers', type=int, default=0)
        p.add_argument('--lora', nargs='*', help='llama.cpp: adapter.gguf files; vLLM: name=path pairs')
        p.add_argument('--name', default=None, help='model name exposed by the API')
        p.add_argument('--log', default=None, help='file for the engine log')

    p = sub.add_parser('data', help='inspect a dataset split')
    task_args(p)
    p.add_argument('--n', type=int, default=None)
    p.add_argument('--show', action='store_true')
    p.set_defaults(func=cmd_data)

    p = sub.add_parser('train', help='fine-tune with LoRA, QLoRA or full fine-tuning')
    task_args(p, 'train')
    p.add_argument('--model', required=True, help='base model: Hub id or local folder')
    p.add_argument('--out', required=True)
    p.add_argument('--method', default='lora', choices=['lora', 'qlora', 'full'])
    p.add_argument('--backend', default='peft', choices=['peft', 'unsloth'])
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--alpha', type=int, default=None)
    p.add_argument('--targets', default='all', help='all | attention | comma-separated module names')
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--schedule', default='cosine', choices=['cosine', 'constant'])
    p.add_argument('--max-source-tokens', type=int, default=768)
    p.add_argument('--max-target-tokens', type=int, default=256)
    p.add_argument('--n-train', type=int, default=2400)
    p.add_argument('--n-dev', type=int, default=50)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--save-steps', type=int, nargs='*')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--resume', action='store_true')
    p.set_defaults(func=cmd_train)

    p = sub.add_parser('export', help='merge an adapter, convert to GGUF and quantize')
    p.add_argument('--base', required=True)
    p.add_argument('--adapter', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--name', default='model')
    p.add_argument('--levels', nargs='*', default=['Q8_0', 'Q4_K_M'], help='llama.cpp quantization types')
    p.add_argument('--adapter-gguf', action='store_true', help='also write the adapter as a separate GGUF file')
    p.add_argument('--keep-merged', action='store_true')
    p.set_defaults(func=cmd_export)

    p = sub.add_parser('verify', help='check model files against the hashes in their manifest')
    p.add_argument('folder')
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser('serve', help='start a model server (llama.cpp or vLLM)')
    engine_args(p)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser('gateway', help='start the gateway in front of a running model server')
    p.add_argument('--upstream', default=None)
    p.add_argument('--model', default=None)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=int(os.environ.get('PORT', 8000)))
    p.add_argument('--task', default=None)
    p.add_argument('--audit-log', default=None)
    p.add_argument('--otlp-endpoint', default=None)
    p.add_argument('--allow-external', action='store_true', help='turn sovereign mode off: allow an upstream outside the local network')
    p.set_defaults(func=cmd_gateway)

    p = sub.add_parser('up', help='start a model server and the gateway together')
    engine_args(p)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=int(os.environ.get('PORT', 8000)))
    p.add_argument('--task', default=None)
    p.add_argument('--audit-log', default=None)
    p.set_defaults(func=cmd_up)

    p = sub.add_parser('summarize', help='summarize a text file through a running endpoint')
    p.add_argument('file', help="path, or '-' for standard input")
    client_args(p)
    p.add_argument('--task', default='billsum')
    p.add_argument('--max-tokens', type=int, default=None)
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser('eval', help='score a running endpoint on a test split')
    task_args(p)
    client_args(p)
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--shots', type=int, default=0, help='worked examples in the prompt (few-shot)')
    p.add_argument('--shot-data', default=None)
    p.add_argument('--concurrency', type=int, default=1)
    p.add_argument('--cache', default=None, help='JSON-lines file for per-document outputs (resumable)')
    p.add_argument('--out', default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser('loadtest', help='throughput and latency at several client counts')
    task_args(p)
    client_args(p)
    p.add_argument('--concurrency', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--requests', type=int, default=None, help='requests per client count (default: 8, or twice the client count)')
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--out', default=None)
    p.set_defaults(func=cmd_loadtest)

    p = sub.add_parser('cost', help='self-hosted cost against hosted APIs and the volume where they cross')
    p.add_argument('--rps', type=float, required=True, help='sustained requests per second of one machine (from sovai loadtest)')
    p.add_argument('--hourly', type=float, required=True, help='machine cost in USD per hour')
    p.add_argument('--fixed-monthly', type=float, default=0.0)
    p.add_argument('--utilisation', type=float, default=0.5)
    p.add_argument('--input-tokens', type=float, default=900)
    p.add_argument('--output-tokens', type=float, default=180)
    p.add_argument('--api-model', nargs='*', help='hosted models to compare with (default: all with a recorded list price)')
    p.add_argument('--batch', action='store_true', help='use batch prices for the hosted API')
    p.add_argument('--input-price', type=float, default=None, help='custom API price, USD per million input tokens')
    p.add_argument('--output-price', type=float, default=None)
    p.set_defaults(func=cmd_cost)

    p = sub.add_parser('doctor', help='check that the deployment stays on your own network')
    p.add_argument('--upstream', default=os.environ.get('SOVAI_UPSTREAM', 'http://127.0.0.1:8080/v1'))
    p.add_argument('--models', default=None, help='folder with a manifest.json to verify')
    p.set_defaults(func=cmd_doctor)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:                 # output piped into a command that stopped reading, such as head
        try:
            sys.stdout.close()
        except OSError:
            pass
        return 0
    except ImportError as e:
        extra = {'fastapi': 'api', 'uvicorn': 'api', 'torch': 'train', 'transformers': 'train', 'peft': 'train', 'datasets': 'data'}.get(e.name or '')
        hint = f' Install it with: pip install "sovereign-ai-engine[{extra}]"' if extra else ''
        print(f'error: this command needs the package {e.name!r}.{hint}', file=sys.stderr)
        return 1
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
