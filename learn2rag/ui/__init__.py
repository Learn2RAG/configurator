from functools import wraps
from pathlib import Path
import atexit
import importlib
import logging
import math
import os
import secrets
import shutil
import signal
import socket
import threading
import time
from typing import Any, Callable, ParamSpec, TypeVar
import urllib

from babel import negotiate_locale
from flask import Flask, flash, redirect as flask_redirect, render_template, request, make_response, url_for
from flask_babel import Babel, gettext, ngettext, pgettext  # type: ignore[import-untyped]
from pydantic import ValidationError, TypeAdapter
from werkzeug.wrappers import Response
import flask.logging
import ollama
import uvicorn
import yaml
import werkzeug.wrappers

from learn2rag.compose import Project
from learn2rag.evaluation.tools import read_dataset_qa
import learn2rag.data
import learn2rag.pipeline.llm
from learn2rag.pipeline import llm_probe
from ..bootstrap import setup_flask as learn2rag_bootstrap_setup
from ..data.models import LanguageModelInput
from ..data.pipelines import PipelineInput
from ..data.sources import DataSourceInputAdapter, DataSourceInputUnion
from ..importer.utils.import_state import ImportState


from ..utils import (
    is_windows,
    normalize_path,
    open_web_browser,
    python_package_version,
    save_data_path,
    vc_commit_id,
)

import platformdirs

docs_dir = platformdirs.user_documents_dir()

import werkzeug
def redirect(url: str) -> 'werkzeug.wrappers.response.Response':
    if 'HX-Boosted' in request.headers:
        response = make_response('', 204)
        response.headers['HX-Redirect'] = url
        return response
    else:
        return flask_redirect(url)


def start_project(name: str, template_file: Path, storage_path: Path, render_context: dict[str, Any]={}) -> Project:
    logging.debug('UI starting project: %s', name)
    logging.debug('Storage path: %s', storage_path)
    project = None
    if project := Project.get(name):
        assert not project.running
        project.remove()

    storage_path.mkdir(parents=True, exist_ok=True)

    project = Project.create(template_file, name, template=True, template_context=render_context | {
        'is_windows': is_windows(),
        'learn2rag_path': Path('.').absolute(),
        'storage_path': storage_path,
    })
    assert project is not None, 'project should not be None'
    project.start()
    return project


def stop_project(name: str) -> None:
    project = Project.get(name)
    assert project is not None, 'project should not be None'
    project.stop()

def find_free_ports(n: int, *, configured_ports: list[int] | None = None, preferred_ports: list[int] | None = None) -> list[int]:
    """
    Finds n free ports. Prioritizes preferred_ports if provided.
    """
    configured_ports = configured_ports or []
    preferred_ports = preferred_ports or []

    ports = [*configured_ports]

    # 1. Try preferred ports first
    for p in filter(lambda p: p not in ports, preferred_ports):
        if len(ports) >= n:
            break
        logging.debug('Checking if preferred port %d is available...', p)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                # Set REUSEADDR to handle ports in TIME_WAIT state
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(('', p))
                logging.debug('Port %d is free. Allocating.', p)
                ports.append(p)
        except OSError:
            logging.warning('Port %d is busy. Trying next...', p)
            continue  # Port is taken, skip to next or fallback

    # 2. Fallback to OS-assigned random ports if we still need more
    remaining = n - len(ports)
    if remaining > 0:
        logging.debug('Still need %d ports. Falling back to OS-assigned random ports.', remaining)
        temp_sockets = []
        for _ in range(remaining):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(('', 0))
            ports.append(s.getsockname()[1])
            logging.info('OS assigned random port %d.', s.getsockname()[1])
            temp_sockets.append(s)

        for s in temp_sockets:
            s.close()
    logging.debug('Final allocated ports: %s', ports)
    return ports


def merge(source: dict[str, Any], destination: dict[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, dict):
            node = destination.setdefault(key, {})
            merge(value, node)
        else:
            destination[key] = value
    return destination


def pipeline_status_file(pipeline: dict[str, Any]) -> Path:
    return normalize_path(Path(pipeline['storage_path'])) / 'logs' / 'status.log'


def pipeline_status_message(pipeline: dict[str, Any]) -> str:
    try:
        return pipeline_status_file(pipeline).read_text().splitlines()[-1]
    except (FileNotFoundError, IndexError):
        return ''


def create_app(config: dict[str, Any]={}) -> Flask:
    # create and configure the app
    default_instance_path = save_data_path('Learn2RAG', 'instance')

    app = Flask(
        __name__,
        instance_path=config.get('flask', {}).get('instance_path', default_instance_path),
    )
    # Logging is configured by the launcher (logging.yml); Flask's own handler would print every record a second time
    app.logger.removeHandler(flask.logging.default_handler)
    app.config.from_mapping(
        SECRET_KEY='dev',
        OLLAMA={'port': 11434},
        SUGGESTED_MODELS={},
    )
    packaged_config = yaml.safe_load((importlib.resources.files(__package__) / 'config.yml').open())
    app.logger.debug('Packaged config: %s', packaged_config)
    app.config.from_mapping(merge(config, packaged_config))

    learn2rag_bootstrap_setup(app)

    # ensure the instance folder exists
    try:
        os.makedirs(app.instance_path)
    except OSError:
        pass

    babel = Babel(app)

    def get_locale() -> str:
        translations = list(map(str, babel.list_translations()))
        default_translation = 'de'  # FIXME
        translation = negotiate_locale((x.replace('-', '_') for x in request.accept_languages.values()), translations) or default_translation
        # app.logger.debug('Available translations: %s; accept languages: %s; chosen translation: %s', translations, request.accept_languages, translation)
        return translation
    babel.init_app(app, locale_selector=get_locale)

    app.logger.debug('cwd: %s', os.getcwd())
    app.logger.debug('root_path: %s', app.root_path)
    assert app.template_folder is not None
    compose_template_path = Path(app.root_path) / app.template_folder / 'compose'
    pipelines_template_path = compose_template_path / 'pipelines'
    components_template_path = compose_template_path / 'components'
    pipeline_templates = {str(item.stem): yaml.safe_load(item.open()) for item in pipelines_template_path.glob('*.yml')}
    app.logger.debug('Loaded %i pipeline_templates: %s', len(pipeline_templates), list(pipeline_templates.keys()))

    @app.before_request
    def simple_auth() -> 'werkzeug.wrappers.response.Response | None':
        # https://github.com/pallets/werkzeug/blob/main/examples/httpbasicauth.py
        if conf := app.config.get('SIMPLE_AUTH'):
            auth = request.authorization
            username_ok = secrets.compare_digest(str(auth.username if auth else '').encode('utf-8'), str(conf['username']).encode('utf-8'))
            password_ok = secrets.compare_digest(str(auth.password if auth else '').encode('utf-8'), str(conf['password']).encode('utf-8'))
            if not (auth and username_ok and password_ok):
                return werkzeug.wrappers.Response('login required', 401, {"WWW-Authenticate": 'Basic realm="Learn2RAG"'})
        return None

    app.jinja_env.filters['mask_secret'] = learn2rag.pipeline.llm.mask_secret

    @app.context_processor
    def inject_info() -> dict[str, Any]:
        return {
            'compose_templates': pipeline_templates,
            'ollama_available': hasattr(app, 'ollama_client'),
            'default_storage_prefix': app.instance_path + '/storage/',
            'firststeps_storage_path': app.instance_path + '/storage/example',
            'debug_logging': config.get('logging', {}).get('debug', False),
            'current_timestamp': math.floor(time.time()),
            'llm': learn2rag.pipeline.llm,
            'docs_dir': docs_dir,
        }

    @app.context_processor
    def inject_data() -> dict[str, Any]:
        suggested_models = app.config.get('SUGGESTED_MODELS', {})
        return {
            'suggested_models': suggested_models,
            'firststeps_model': suggested_models.get('gemma4_31b'),
            'models': learn2rag.data.get_all(app.instance_path, 'models'),
            'sources': learn2rag.data.get_all(app.instance_path, 'sources'),
            'pipelines': learn2rag.data.get_all(app.instance_path, 'pipelines'),
        }

    atexit.register(atexit_handler)

    # TODO: let the user configure the directory for ollama data before starting it?
    ollama_binary = Path('.').absolute() / 'services' / 'ollama' / ('ollama.exe' if is_windows() else 'bin/ollama')
    if not ollama_binary.is_file():
        # Not an error: Ollama is optional when only external LLM APIs are used.
        app.logger.info('Ollama is not installed (%s not found); local models are disabled', ollama_binary)
    else:
        try:
            project = start_project('ollama', components_template_path / 'ollama.yml', Path(app.instance_path) / 'ollama', app.config['OLLAMA'])
            setattr(app, 'ollama_client', ollama.Client(host='http://localhost:' + str(app.config['OLLAMA']['port'])))
        except Exception as e:
            app.logger.exception('Ollama is already running or failed to start')

    @app.context_processor
    def inject_version() -> dict[str, str | None]:
        return {
            'learn2rag_package_version': python_package_version('learn2rag'),
            'vc_commit_id': vc_commit_id(),
        }

    def remove_pipeline_storage_directory(storage_path: Path) -> bool:
        try:
            storage_path = normalize_path(storage_path)
            shutil.rmtree(storage_path)
            flash(pgettext('flash', 'Directory removed: %(path)s', path=storage_path))
        except FileNotFoundError:
            # storage directory may be not created yet
            app.logger.info('Directory was not removed since it does not exist: %s', storage_path)
        except Exception as e:
            app.logger.error('Failed to remove directory: %s, %s', storage_path, e)
            flash(pgettext('flash', 'Failed to remove directory: %(path)s: %(message)s', path=storage_path, message=e), 'error')
            return False
        return True

    P = ParamSpec("P")
    R = TypeVar("R")
    def validate_input(attr: str, adapter: TypeAdapter[Any], context: dict[str, Any] | None = None) -> Callable[[Callable[P, R]], Callable[P, R | Response]]:
        def decorator(handler: Callable[P, R]) -> Callable[P, R | Response]:
            @wraps(handler)
            def wrapper(*args: P.args, **kwargs: P.kwargs) -> R | Response:
                try:
                    data = adapter.validate_python(getattr(request, attr), context=context)
                except ValidationError as e:
                    app.logger.exception('Input validation failed')
                    if request.method == 'POST':
                        flash(pgettext('flash', 'Problem with your input: %(message)s', message='; '.join(f'{ed['loc']}: {ed['msg']}' for ed in e.errors())))
                    return redirect(request.url)
                return handler(*args, data=data, **kwargs)
            return wrapper
        return decorator

    @app.get('/')
    def start() -> 'str | werkzeug.wrappers.response.Response':
        pipelines = learn2rag.data.get_all(app.instance_path, 'pipelines')
        projects = Project.get_all()
        running_pipelines = sum(1 for k, p in projects.items() if k in pipelines and p.running)

        return render_template(
            'start.html',
            running_pipelines=running_pipelines
        )

    def list_ollama_models() -> list[Any]:
        ollama_models = []
        try:
            if hasattr(app, 'ollama_client'):
                ollama_models = app.ollama_client.list()
                app.logger.info('Ollama models: %s', ollama_models)
                if hasattr(ollama_models, "models"):
                    ollama_models = ollama_models.models
                else:
                    app.logger.warning('ollama list response has no models attribute')
        except Exception as e:
            app.logger.warning("Ollama not available: %s", e)
        return ollama_models

    def probe_error_message(result: llm_probe.ProbeResult) -> str:
        messages = {
            llm_probe.UNREACHABLE: gettext('The API URL is not reachable. Check the API URL and the network connection.'),
            llm_probe.UNAUTHORIZED: gettext('The access token was rejected. Check the access token.'),
            llm_probe.NOT_AN_API: gettext('The API URL does not point to a language model API. Check the API type and the API URL. For OpenAI compatible APIs the URL usually ends with /v1, for Ollama servers select the API type Ollama.'),
            llm_probe.MODEL_NOT_FOUND: gettext('The language model was not found. Check the language model name and the API URL.'),
            llm_probe.NOT_DOWNLOADED: gettext('The language model is not available on the Ollama server. Download it there first or check the language model name.'),
            llm_probe.LOAD_TIMEOUT: gettext('The language model was not loaded into memory in time. Try again later.'),
            llm_probe.SERVER_ERROR: gettext('The API server reported an error, for example a timeout while loading the language model. Try again later.'),
            llm_probe.UNSUPPORTED: gettext('The language model rejected all test requests.'),
            llm_probe.FAILED: gettext('The language model could not be tested.'),
        }
        message = messages.get(result.error or '', messages[llm_probe.FAILED])
        return str(gettext('%(message)s Details: %(detail)s', message=message, detail=result.detail))

    # Background probes of Ollama models, which have to be loaded into memory first
    model_probe_jobs: dict[str, dict[str, Any]] = {}
    failed_model_forms: dict[str, dict[str, Any]] = {}
    model_probe_lock = threading.Lock()

    def suggested_num_ctx(model: str) -> int | None:
        for suggested in app.config.get('SUGGESTED_MODELS', {}).values():
            suggested_config = suggested.get('config', {})
            if suggested_config.get('model') == model and suggested_config.get('num_ctx') is not None:
                return int(suggested_config['num_ctx'])
        return None

    def without_token(form: Any) -> dict[str, Any]:
        '''Forms shown again after an error never contain the token, the user has to enter it again'''
        return {key: value for key, value in form.items() if key != 'token'}

    def start_model_probe(entry: dict[str, Any], form: dict[str, Any], save_on_failure: bool) -> str:
        job_id = secrets.token_urlsafe(8)
        job: dict[str, Any] = {
            'entry': entry, 'form': without_token(form), 'save_on_failure': save_on_failure,
            'state': 'loading', 'elapsed': 0.0, 'result': None, 'saved': False,
        }

        def run() -> None:
            nonlocal entry
            entry = job['entry'] = with_ollama_num_ctx(entry)
            kwargs = {'url': entry['url'], 'token': entry['token'], 'model': entry['model'],
                      'num_ctx': entry.get('num_ctx')}
            result = llm_probe.load_ollama_model(
                **kwargs, on_wait=lambda elapsed: job.update(elapsed=elapsed))
            if result is None:
                job['state'] = 'testing'
                result = llm_probe.probe_model(api=learn2rag.pipeline.llm.LLMApi(entry['api']), **kwargs)
            # Save here, not when the browser polls, so closing the page does not lose the model
            saved = result.ok or save_on_failure
            if saved:
                try:
                    save_model(entry, result)
                except Exception:
                    app.logger.exception('Failed to save language model %s', entry['label'])
                    saved = False
            # The token is not needed anymore, do not keep it in memory until the browser asks
            job.update(state='done', result=result, saved=saved, entry=without_token(entry))

        with model_probe_lock:
            model_probe_jobs[job_id] = job
        threading.Thread(target=run, daemon=True, name=f'model-probe-{job_id}').start()
        return job_id

    def save_model(entry: dict[str, Any], probe: llm_probe.ProbeResult) -> None:
        '''Stores the model; independent of any request, so it also works from the probe thread'''
        learn2rag.data.create_entry(app.instance_path, 'models', {**entry, **(probe.settings or {})})

    def with_ollama_num_ctx(entry: dict[str, Any]) -> dict[str, Any]:
        '''The context the model is tested with has to be the one used later, so it is stored'''
        if learn2rag.pipeline.llm.LLMApi(entry['api']) != learn2rag.pipeline.llm.LLMApi.Ollama or entry.get('num_ctx') is not None:
            return entry
        num_ctx = suggested_num_ctx(entry['model']) or llm_probe.ollama_num_ctx(
            url=entry['url'], token=entry['token'], model=entry['model'])
        return {**entry, 'num_ctx': num_ctx}

    def flash_model_added(entry: dict[str, Any]) -> None:
        flash(pgettext('flash', 'Added a new language model configuration: %(label)s', label=entry['label']))

    def render_model_form(form: dict[str, Any]) -> str:
        return render_template(
            'models_page.html',
            ollama_models=list_ollama_models(),
            model_form=without_token(form),
        )

    @app.get('/models')
    def models_list() -> 'str | werkzeug.wrappers.response.Response':
        with model_probe_lock:
            form = failed_model_forms.pop(request.args.get('retry', ''), None)
        if form is not None:
            return render_model_form(form)
        return render_template(
            'models_page.html',
            ollama_models=list_ollama_models(),
        )

    model_input_context = {
        'local_llm_url': 'http://127.0.0.1:' + str(app.config['OLLAMA']['port']) + '/',
    }

    @app.get('/check/model')
    @validate_input('args', TypeAdapter(LanguageModelInput), model_input_context)
    def model_check(*, data: LanguageModelInput) -> 'str | werkzeug.wrappers.response.Response':
        try:
            cls = learn2rag.pipeline.llm.llms[data.api]
            return render_template('models_check_success.html', models=cls.models(str(data.url), data.token))
        except Exception as e:
            app.logger.exception('Language model check failed')
            return render_template('models_check_failure.html', message=e)

    @app.post('/models')
    @validate_input('form', TypeAdapter(LanguageModelInput), model_input_context)
    def model_create(*, data: LanguageModelInput) -> 'str | werkzeug.wrappers.response.Response':
        if request.form.get('ollama') == 'pull':
            if data.api == learn2rag.pipeline.llm.LLMApi.Ollama:
                # TODO setup tokens for locally running ollama
                if data.model.find(':') == -1:
                    data.model += ':latest'
                start_project('ollama_download', components_template_path / 'ollama-download.yml', Path(app.instance_path) / 'ollama_download', {'model': data.model})
                return flask_redirect(url_for('model_pulling', model=data.model, api=data.api.value))

        # api and url as strings, like they are read back from the stored entry
        entry: dict[str, Any] = data.model_dump(mode='json')
        if data.api == learn2rag.pipeline.llm.LLMApi.Ollama:
            check = llm_probe.check_ollama_model(url=entry['url'], token=data.token, model=data.model)
            if check.error is not None:
                flash(probe_error_message(check.error), 'error')
                return render_model_form(request.form)
            if not check.loaded:
                # Loading may take minutes, continue in the background
                job_id = start_model_probe(entry, dict(request.form), save_on_failure=False)
                return redirect(url_for('model_probing', job_id=job_id))
        entry = with_ollama_num_ctx(entry)
        probe = llm_probe.probe_model(api=data.api, url=entry['url'], token=data.token, model=data.model,
                                      num_ctx=entry.get('num_ctx'))
        if not probe.ok:
            # Stay on the form, so the user can correct the configuration
            flash(probe_error_message(probe), 'error')
            return render_model_form(request.form)
        save_model(entry, probe)
        flash_model_added(entry)
        return redirect(url_for('models_list'))

    @app.get('/models/probe/<job_id>')
    def model_probing(job_id: str) -> 'str | werkzeug.wrappers.response.Response':
        if job_id not in model_probe_jobs:
            return flask_redirect(url_for('models_list'))
        return render_template('model_probing_page.html', job_id=job_id)

    @app.get('/models/probe/<job_id>/status')
    def model_probing_status(job_id: str) -> 'str | werkzeug.wrappers.response.Response':
        with model_probe_lock:
            job = model_probe_jobs.get(job_id)
            if job is not None and job['state'] == 'done':
                del model_probe_jobs[job_id]
        if job is None:
            res = make_response('')
            res.headers['HX-Redirect'] = url_for('models_list')
            return res
        if job['state'] != 'done':
            return render_template('model_probing.html', job=job)
        probe: llm_probe.ProbeResult = job['result']
        target = url_for('models_list')
        if job['saved']:
            flash_model_added(job['entry'])
            if not probe.ok:
                # The model is downloaded anyway, it was kept with the default settings
                flash(probe_error_message(probe), 'error')
        elif probe.ok or job['save_on_failure']:
            flash(gettext('The language model configuration could not be saved.'), 'error')
        else:
            flash(probe_error_message(probe), 'error')
            with model_probe_lock:
                failed_model_forms[job_id] = job['form']
            target = url_for('models_list', retry=job_id)
        res = make_response('')
        res.headers['HX-Redirect'] = target
        return res

    @app.get('/models/download')
    @validate_input('args', TypeAdapter(LanguageModelInput), model_input_context)
    def model_pulling(*, data: LanguageModelInput) -> 'str | werkzeug.wrappers.response.Response':
        ollama_downloader = Project.get('ollama_download')
        if ollama_downloader is not None and ollama_downloader.running:
            return render_template('model_pulling.html')
        if ollama_downloader is not None and not ollama_downloader.running:
            ollama_downloader.remove()
            ollama_models = list_ollama_models()
            if any(ollama_model.model == data.model for ollama_model in ollama_models):
                flash(pgettext('flash', 'Downloaded a language model: %(model)s', model=data.model))
                job_id = start_model_probe(data.model_dump(mode='json'), {}, save_on_failure=True)
                res = make_response(render_template('model_pulling_success.html'))
                res.headers['HX-Redirect'] = url_for('model_probing', job_id=job_id)
                return res
        flash(pgettext('flash', 'Failed to download a language model: %(model)s', model=data.model), 'error')
        res = make_response(render_template('model_pulling_failure.html'))
        res.headers['HX-Redirect'] = url_for('models_list')
        return res

    @app.post('/models/<name>')
    def model_action(name: str) -> 'str | werkzeug.wrappers.response.Response':
        model = learn2rag.data.get_entry(app.instance_path, 'models', name)
        if model is None:
            flash(pgettext('flash', 'The requested language model configuration is not found'), 'error')
        else:
            pipelines = learn2rag.data.get_all(app.instance_path, 'pipelines')
            if any(True for p in pipelines.values() if name == p['language_model']):
                flash(pgettext('flash', 'Some configured pipelines use this language model configuration, remove them first'), 'error')
            else:
                # TODO if the model is on a local Ollama instance, remove it from there as well
                learn2rag.data.delete_entry(app.instance_path, 'models', name)
                flash(pgettext('flash', 'Removed language model configuration: %(label)s', label=model['label']))
        return redirect(url_for('models_list'))

    @app.get('/sources')
    def sources_list() -> 'str | werkzeug.wrappers.response.Response':
        return render_template(
            'sources_page.html',
            example_local_path=docs_dir,
            example_drupal_content_types='article, page, recipe',
        )

    @app.get('/check/source')
    @validate_input('args', DataSourceInputAdapter)
    def source_check(*, data: DataSourceInputUnion) -> 'str | werkzeug.wrappers.response.Response':
        return render_template(f'sources_check_{data.type.value}.html', **data.check())

    @app.post('/sources')
    @validate_input('form', DataSourceInputAdapter)
    def source_create(*, data: DataSourceInputUnion) -> 'str | werkzeug.wrappers.response.Response':
        learn2rag.data.create_entry(app.instance_path, 'sources', data.model_dump())
        flash(pgettext('flash', 'Added a new data source configuration: %(label)s', label=data.label))
        return redirect(url_for('sources_list'))

    @app.post('/sources/<name>')
    def source_action(name: str) -> 'str | werkzeug.wrappers.response.Response':
        source = learn2rag.data.get_entry(app.instance_path, 'sources', name)
        if source is None:
            flash(pgettext('flash', 'The requested data source configuration is not found'), 'error')
        else:
            pipelines = learn2rag.data.get_all(app.instance_path, 'pipelines')
            if any(True for p in pipelines.values() if name in p['sources']):
                flash(pgettext('flash', 'Some configured pipelines use this data source configuration, remove them first'), 'error')
            else:
                learn2rag.data.delete_entry(app.instance_path, 'sources', name)
                flash(pgettext('flash', 'Removed data source configuration: %(label)s', label=source['label']))
        return redirect(url_for('sources_list'))

    @app.get('/pipelines')
    def pipelines_list() -> 'str | werkzeug.wrappers.response.Response':
        pipelines = learn2rag.data.get_all(app.instance_path, 'pipelines')
        for pipeline in pipelines.values():
            pipeline['status_message'] = pipeline_status_message(pipeline)
        context = {
            'pipelines': pipelines,
            'projects': Project.get_all(),
        }
        template = 'pipelines_list.html' if request.headers.get('HX-Request') else 'pipelines_page.html'
        return render_template(template, **context)

    @app.get('/check/pipeline')
    @validate_input('args', TypeAdapter(PipelineInput))
    def pipeline_check(*, data: PipelineInput) -> 'str | werkzeug.wrappers.response.Response':
        return render_template(f'pipelines_check.html', **data.check())

    @app.post('/pipelines')
    @validate_input('form', TypeAdapter(PipelineInput))
    def pipeline_create(*, data: PipelineInput) -> 'str | werkzeug.wrappers.response.Response':
        name = learn2rag.data.create_entry(app.instance_path, 'pipelines', data.model_dump())
        flash(pgettext('flash', 'Added a new pipeline configuration: %(label)s', label=data.label))
        if request.form.get('now'):
            pipeline = learn2rag.data.get_entry(app.instance_path, 'pipelines', name)
            assert pipeline is not None
            start_pipeline(name, pipeline, 'continuous')
        return redirect(url_for('pipeline_details', name=name))

    def start_pipeline(name: str, pipeline: dict[str, Any], template_name: str) -> None:
        storage_path = normalize_path(pipeline['storage_path'])

        has_ssl = bool(app.config.get("TLS"))
        url = urllib.parse.urlparse(request.base_url)
        assert url.scheme

        sources = learn2rag.data.get_entries(app.instance_path, 'sources', pipeline['sources'])
        for path_name, source in sources.items():
            if 'path' in source:
                source['path'] = str(normalize_path(source['path']))

        #  Fetch the language model configuration first let see if it works
        language_model = learn2rag.data.get_entry(app.instance_path, 'models', pipeline['language_model'])
        app.logger.info(f"Original LLM API URL: {language_model.get('url')}")
        if has_ssl and language_model.get('url') and language_model['url'].startswith('http://'):
            # FIXME
            language_model['url'] = language_model['url'].replace('http://', 'https://', 1)
            app.logger.info(f"SSL detected. Altered LLM API URL to: {language_model['url']}")

        # Per-model defaults (reasoning, num_ctx) from SUGGESTED_MODELS, matched by model name.
        # Only for entries which were not probed: a probed entry always contains temperature,
        # a missing reasoning there means the model default and must not be overridden.
        if 'temperature' not in language_model:
            for suggested in app.config.get('SUGGESTED_MODELS', {}).values():
                suggested_config = suggested.get('config', {})
                if suggested_config.get('model') == language_model.get('model'):
                    for key in ('reasoning', 'num_ctx'):
                        if key in suggested_config:
                            language_model.setdefault(key, suggested_config[key])
                    break

        # Format the import config
        import_config = {
            'loaders': [{
                'loader_id': name,
                'loader_type': {
                    # FIXME
                    'local': 'DirectoryLoader',
                    'web': 'HTMLLoader',
                    'sharepoint': 'SharepointLoader',
                    'drupal': 'DrupalLoader',
                    'jira': 'JiraLoader',
                    'mediawiki': 'MediaWikiLoader',
                }.get(source.get(
                    'type',
                    'local'  # FIXME: remove this later and throw Exception
                )),
                'recursive': 'True',  # DirectoryLoader; FIXME: add this in the interface
                **{key: value for key, value in source.items() if key not in ['type']},
            } for name, source in sources.items()],
        }

        optimization_registry = {
            "datasets": {
                "training": {
                    "subdirectory": "", "split": "train",
                    "fields": {"q": "question", "a": "answer", "id": "id"},
                    "path": str(storage_path / 'training.csv')
                }
            },
            "prompts": {
                "default":
                "# Role and Objective\nYou will act as a smart AI chatbot that answers questions only by using the content from the provided information list.\n\n  # Instructions\n- Respond in the language of the question.\n - Answer clear and concise.\n- Only use the provided information.\n        - NEVER use your general knowledge.\n\n # Information:\n{context}"
                ,
                "concise":
                "Answer the question using ONLY the provided information.   Be concise and direct. If the information does not contain the answer, say so.\n\n        Information:\n{context}"
                ,
                "detailed":
                "You are a knowledgeable assistant. Using ONLY the provided information below,        answer the question thoroughly. Cite your sources.         If the information is insufficient, state that clearly.\n\n        Information:\n{context}"
            }
        }

        render_context = {
            'config': app.config,
            'learn2rag_hostname': url.hostname,
            'pipeline': pipeline,
            'language_model': language_model,
            'import_config': import_config,
            'optimization_registry': optimization_registry,
            'debug_logging': config.get('logging', {}).get('debug', False),
            'qdrant_api_key': secrets.token_hex(16),
            # FIXME
            'learn2rag_scheme': 'https' if has_ssl else url.scheme
        }

        assert pipeline_templates[template_name]
        template_file = pipelines_template_path / (template_name + '.yml')

        with open(template_file) as f:
            content = yaml.safe_load(f)
            port_names = content.get('ports', [])
            configured_ports = pipeline.get('ports', [])

            ports = find_free_ports(len(port_names), configured_ports=configured_ports, preferred_ports=app.config.get('PREFERRED_PORTS', range(9001, 9011)))
            render_context['ports'] = dict(zip(port_names, ports))

        try:
            project = start_project(name, template_file, storage_path, render_context)
            if project and project.running:
                flash(pgettext('flash', 'Started the pipeline: %(label)s', label=pipeline['label']))
            else:
                flash(pgettext('flash', 'Failed to start the pipeline: %(label)s', label=pipeline['label']), 'error')
        except Exception as e:
            app.logger.exception('Could not start the pipeline: %s (%s)', pipeline['label'], name)
            flash(pgettext('flash', 'Could not start the pipeline: %(message)s', message=e), 'error')

        # TODO "load" the corresponding Ollama model

    @app.get('/pipelines/<name>')
    def pipeline_details(name: str) -> 'str | werkzeug.wrappers.response.Response':
        try:
            pipeline = learn2rag.data.get_entry(app.instance_path, 'pipelines', name)
        except FileNotFoundError:
            flash(pgettext('flash', 'The requested pipeline is not found'), 'error')
            return redirect(url_for('pipelines_list'))
        pipeline['status_message'] = pipeline_status_message(pipeline)
        storage_path = Path(pipeline['storage_path'])
        projects = Project.get_all()  # FIXME: only get one
        import_state = ImportState(str(storage_path / 'import_state.json'))
        import_succeeded_once = any(import_state.get_last_import_time(source) for source in pipeline['sources'])
        allow_open_chat = name in projects and projects[name].health and import_succeeded_once
        try:
            training_dataset = read_dataset_qa(storage_path / 'training.csv', 'train')
            training_examples = training_dataset.select(range(min(3, len(training_dataset))))
            training_total = len(training_dataset)
        except FileNotFoundError:
            training_examples = None
            training_total = None
        return render_template(
            'pipelines_details_page.html',
            name=name,
            pipeline=pipeline,
            import_state=import_state,
            allow_start_chat=import_succeeded_once,
            allow_open_chat=allow_open_chat,
            training_examples=training_examples,
            training_total=training_total,
            projects=projects,
        )

    @app.post('/pipelines/<name>/training')
    def pipeline_details_training_data(name: str) -> 'str | werkzeug.wrappers.response.Response':
        pipeline = learn2rag.data.get_entry(app.instance_path, 'pipelines', name)
        if pipeline is None:
            flash(pgettext('flash', 'The requested pipeline is not found'), 'error')
            return redirect(url_for('pipelines_list'))
        try:
            storage_path = Path(pipeline['storage_path'])
            storage_path.mkdir(parents=True, exist_ok=True)
            training_file = request.files['trainingFile']
            training_file.save(storage_path / 'training.csv')
            flash(pgettext('flash', 'Training data file saved'))
        except Exception:
            app.logger.exception('Could not save the training data file')
            flash(pgettext('flash', 'Could not save the training data file'), 'error')
        return redirect(url_for('pipeline_details', name=name))

    @app.post('/pipelines/<name>')
    def pipeline_action(name: str) -> 'str | werkzeug.wrappers.response.Response':
        pipeline = learn2rag.data.get_entry(app.instance_path, 'pipelines', name)
        if pipeline is None:
            flash(pgettext('flash', 'The requested pipeline is not found'), 'error')
        elif request.form['action'] == 'clean':
            remove_pipeline_storage_directory(pipeline['storage_path'])
        elif request.form['action'] == 'delete':
            ok = remove_pipeline_storage_directory(pipeline['storage_path'])
            if ok:
                learn2rag.data.delete_entry(app.instance_path, 'pipelines', name)
                flash(pgettext('flash', 'Removed pipeline: %(label)s', label=pipeline['label']))
                return redirect(url_for('pipelines_list'))
        elif request.form['action'].startswith('start:'):
            start_pipeline(name, pipeline, request.form['action'].split(':', 2)[1])
        elif request.form['action'] == 'stop':
            try:
                stop_project(name)
                flash(pgettext('flash', 'Stopped the pipeline'))
            except Exception as e:
                app.logger.exception('Could not stop the pipeline')
                flash(pgettext('flash', 'Could not stop the pipeline: %(message)s', message=e), 'error')
        return redirect(url_for('pipeline_details', name=name))

    @app.get('/pipelines/<name>/logs/<file>')
    def pipeline_logs(name: str, file: str) -> 'str | werkzeug.wrappers.response.Response':
        pipeline = learn2rag.data.get_entry(app.instance_path, 'pipelines', name)
        if pipeline is None:
            flash(pgettext('flash', 'The requested pipeline is not found'), 'error')
        elif file in ['debug.log', 'error.log']:
            storage_path = normalize_path(pipeline['storage_path'])
            log_file = storage_path / 'logs' / file
            try:
                content = log_file.read_text()
            except FileNotFoundError:
                content = ''
            return render_template(
                'logs.html',
                content=content,
                file=file,
            )
        return redirect(url_for('pipelines_list'))

    @app.get('/ps')
    def ps_list() -> 'str | werkzeug.wrappers.response.Response':
        projects = Project.get_all()
        return render_template('ps_list.html', projects=projects)

    @app.post('/ps/stop')
    def ps_stop() -> 'str | werkzeug.wrappers.response.Response':
        try:
            stop_project(request.form['name'])
            flash('Stopped')
        except Exception as e:
            flash(f'Failed: {e}', 'error')
        return redirect(url_for('ps_list'))

    @app.post('/shutdown')
    def shutdown_request() -> 'str | werkzeug.wrappers.response.Response':
        threading.Thread(target=shutdown).start()
        return pgettext('shutdown', 'Bye!')  # type: ignore[no-any-return]

    return app


def atexit_handler() -> None:
    logging.debug('Exit handler')
    logging.info('Stopping Ollama...')
    project = Project.get('ollama')
    if project is not None:
        try:
            project.stop()
        except Exception as e:
            logging.error(e)
        try:
            project.remove()
        except Exception as e:
            logging.error(e)
    logging.info('Done')


def shutdown() -> None:
    time.sleep(1)
    logging.debug('Shutdown...')
    atexit_handler()
    os.kill(os.getpid(), signal.SIGTERM)


def main(config: dict[str, Any]) -> None:
    app = create_app(config=config)

    ui_config = config.get('UI', {})
    port = ui_config.get('port', '9000')
    host = '127.0.0.1'
    if 'host' in ui_config:
        host = ui_config['host']
    else:
        logging.warning('By default, interface is only accessible from the same machine')

    ssl_key = config.get('TLS', {}).get('KEYFILE')
    ssl_cert = config.get('TLS', {}).get('CERTFILE')

    use_https = False
    if ssl_key and ssl_cert:
        if os.path.exists(ssl_key) and os.path.exists(ssl_cert):
            logging.debug('TLS enabled')
            use_https = True
        else:
            raise FileNotFoundError(f'The configured TLS files are not found: {ssl_key}, {ssl_cert}')
    else:
        logging.debug('TLS disabled')

    protocol = 'https' if use_https else 'http'
    url = f"{protocol}://localhost:{port}"
    open_web_browser(url)
    logging.info('*' * 60)
    logging.info('Learn2RAG: ' + url)
    logging.info('*' * 60)

    uvicorn_kwargs: dict[str, Any] = {
        "app": app,
        "host": host,
        "port": int(port),
        "log_level": "warning",
        "interface": "wsgi",
    }

    if use_https:
        uvicorn_kwargs["ssl_keyfile"] = ssl_key
        uvicorn_kwargs["ssl_certfile"] = ssl_cert

    try:
        uvicorn.run(**uvicorn_kwargs)
    except SystemExit as e:
        if e.code == 1:
            # FIXME: the previous message with URL is already printed; delay it until further?
            logging.warning('*' * 60)
            logging.warning('It looks like the port is already in use')
            logging.warning('See how to change configuration: https://docs.learn2rag.de/')
            logging.warning('*' * 60)
        raise
