"""Train, evaluate and export the selected raw-only feature profile.

An already-running all-experiments launcher can be followed until its raw
completed marker is safely written. Only then is that launcher retired, before
its subsequent experiments, and its raw evaluation is resumed here.
"""
import argparse
import json
import os
from pathlib import Path
import time

import pandas as pd
import psutil

from ..core import training
from ..core.data import prepare


def _trainer(pid):
    """Return only a matching neural module process; never terminate by PID alone."""
    try:
        process = psutil.Process(int(pid))
        args = process.cmdline()
        valid_launchers = (
            'models.neural.training',
            'models.neural.raw_only',
            'models.neural.pipeline.core.training',
            'models.neural.pipeline.experiments.raw_only',
            'model.neural.training',
            'model.neural.raw_only',
        )
        if ('-m' not in args or args[args.index('-m') + 1] not in valid_launchers):
            raise ValueError('PID does not belong to a neural training launcher')
        if process.pid == os.getpid():
            raise ValueError('Cannot follow the current process')
        return process
    except psutil.NoSuchProcess:
        return None


def wait_for_raw(config, process, interval=1.):
    """Keep the current raw training untouched, then retire only its launcher."""
    marker = Path(config['output_dir']) / 'raw/completed.json'
    signature = training._signature(config)
    while process is not None and process.is_running():
        if marker.exists():
            saved = json.loads(marker.read_text(encoding='utf-8'))
            if saved['signature'] != signature:
                raise ValueError('Raw completion fingerprint differs; launcher was left untouched')
            if training._hash(marker.with_name('best.pt')) != saved['best_sha256']:
                raise ValueError('Raw checkpoint differs; launcher was left untouched')
            # psutil retains creation-time identity, protecting against PID reuse.
            # Raw training is complete. Evaluation can safely be rebuilt from best.pt.
            process.terminate()
            process.wait(timeout=30)
            print('Raw training finished; retired the queued all-experiments launcher.', flush=True)
            return
        time.sleep(interval)


def finalize_raw(config):
    """Evaluate/export a single raw candidate, with no test-driven selection."""
    reports = training.evaluate_experiment(config, 'raw')
    output = Path(config['output_dir'])
    calibration = json.loads((output / 'raw/calibration.json').read_text())
    destination = output / 'final_model'
    training._bundle(config, 'raw', calibration['threshold'], calibration['novelty_threshold'], destination)
    from ..core.inference import load_detector
    load_detector(destination)
    training._json(output / 'selection.json', dict(
        experiment='raw', requested_experiments=['raw'], include_holdouts=False,
        criterion='best validation checkpoint of the requested raw-only development experiment',
        test_used_for_selection=False, signature=training._signature(config)))
    from .baseline import compare_logistic
    baseline = compare_logistic(config)
    pd.DataFrame([*reports.values(), *baseline.values()]).to_csv(output / 'comparison.csv', index=False)
    training._status(config, phase='completed', experiment='raw', experiments=['raw'],
                     include_holdouts=False, final_model=str(destination), exit_code=0)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--feature-profile', choices=('legacy', 'log_bytes'), default='legacy')
    parser.add_argument('--follow-pid', type=int)
    args = parser.parse_args()
    output_dir = args.output or Path(__file__).parent / 'output' / (
        'repair_log_bytes' if args.feature_profile == 'log_bytes' else 'main')
    config = prepare(output_dir, 'main', feature_profile=args.feature_profile)
    output = Path(config['output_dir'])
    status_file = output / 'run_status.json'
    if args.follow_pid is None and status_file.exists():
        previous = json.loads(status_file.read_text())
        candidate = previous.get('pid')
        try:
            active = _trainer(candidate) if candidate and candidate != os.getpid() else None
        except ValueError:
            # A saved PID may have been reused by an unrelated process.
            active = None
        if active is not None:
            raise RuntimeError('A training process is active; use --follow-pid to schedule a raw-only handoff')
    process = _trainer(args.follow_pid) if args.follow_pid is not None else None
    training._json(output / 'execution_control.json', dict(
        controller_pid=os.getpid(), followed_pid=args.follow_pid, experiments=['raw'],
        include_holdouts=False, signature=training._signature(config),
        phase='waiting_for_raw' if process else 'raw_only'))
    print('Requested queue: raw only; supplementary and holdout runs disabled.', flush=True)
    try:
        wait_for_raw(config, process)
        training._json(output / 'execution_control.json', dict(
            controller_pid=os.getpid(), experiments=['raw'], include_holdouts=False,
            signature=training._signature(config), phase='raw_only'))
        training.train_novelty(config)
        training.train_experiment(config, 'raw')
        final = finalize_raw(config)
        print(f'RAW_ONLY_COMPLETE: {final}', flush=True)
    except BaseException as error:
        # While following, the original training status must remain authoritative.
        if process is None or not process.is_running():
            training._status(config, phase='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                             experiment='raw', error=f'{type(error).__name__}: {error}', exit_code=1)
        raise


if __name__ == '__main__':
    main()
