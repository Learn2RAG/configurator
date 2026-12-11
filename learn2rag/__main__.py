import argparse
import importlib
import importlib.resources
import logging
import logging.config
import os
import pathlib
import sys
from datetime import datetime, timedelta
from types import TracebackType
from typing import Any, Unpack

import yaml
# TODO: apscheduler 4.x would come with py.typed
# https://github.com/agronholm/apscheduler/issues/648#issuecomment-1195304357
from apscheduler.schedulers.blocking import BlockingScheduler  # type: ignore[import-untyped]
from apscheduler.triggers.interval import IntervalTrigger  # type: ignore[import-untyped]
from pydantic import TypeAdapter


class LauncherArgumentParser(argparse.ArgumentParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument('module', type=str, nargs='?', default='learn2rag.ui')
        self.add_argument('--logging-config', type=pathlib.Path)
        self.add_argument('--schedule-interval', type=TypeAdapter(timedelta).validate_python)


def excepthook(*exc_info: Unpack[tuple[type[BaseException], BaseException, TracebackType | None]]) -> None:
    os.environ['NO_COLOR'] = '1'
    logging.critical('Uncaught exception', exc_info=exc_info)
    # also print it since logging might be not configured properly
    print(f'Uncaught exception: {exc_info}')
    sys.__excepthook__(*exc_info)


def configure_logging(config_path: pathlib.Path, debug: bool) -> None:
    if config_path is None:
        if not debug:
            config_path = importlib.resources.files("learn2rag") / "logging.yml"
        else:
            config_path = importlib.resources.files("learn2rag") / "logging-debug.yml"
    if config_path is not None:
        with config_path.open(encoding='utf-8') as f:
            logging.config.dictConfig(yaml.safe_load(f))
    else:
        logging.basicConfig(level=logging.INFO if not debug else logging.DEBUG)
        logging.warning('Using basic logging config')


if __name__ == '__main__':
    # Must run before logging is configured, so console handlers bind to the safe proxies.
    from learn2rag.safe_streams import install_safe_std_streams
    install_safe_std_streams()
    sys.excepthook = excepthook
    config: dict[str, Any] = {}
    try:
        with open('config.yml', 'r') as f:
            config = yaml.safe_load(f) or {}
    except FileNotFoundError:
        if len(sys.argv) == 1:
            print('You can create config.yml for more configuration options')
            print('https://docs.learn2rag.de/en/basic/administrator/#advanced-configuration')

    args, rest = LauncherArgumentParser().parse_known_args()
    configure_logging(args.logging_config, config.get('logging', {}).get('debug', False))
    logging.debug('Learn2RAG launcher starting: %s, %s', args, rest)

    module = importlib.import_module(args.module)

    # TODO
    module_args: tuple[Any, ...] = ()
    module_kwargs = {}
    if args.module == 'learn2rag.ollama_tool':
        # FIXME default config values
        module_args = (
            rest,
        )
        module_kwargs = {'config': config.get('OLLAMA', {'port': 11434})}
    elif args.module == 'learn2rag.importer':
        module_args = (
            module.ImporterArgumentParser().parse_args(rest),
        )
    elif args.module == 'learn2rag.ui':
        module_args = (
            config,
        )
    elif args.module == 'learn2rag.userui':
        module_args = (
            module.ArgumentParser().parse_args(rest),
        )


    if args.schedule_interval:
        scheduler = BlockingScheduler()
        trigger = IntervalTrigger(seconds=args.schedule_interval.total_seconds())
        scheduler.add_job(
            module.main,
            trigger,
            next_run_time=datetime.now(),
            max_instances=1,
            args=module_args,
            kwargs=module_kwargs,
        )
        scheduler.start()
    else:
        result = module.main(*module_args, **module_kwargs)
        if isinstance(result, int) and result != 0:
            sys.exit(result)
