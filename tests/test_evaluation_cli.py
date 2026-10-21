"""Bounded installed command surface without implicit optional model loading."""
from __future__ import annotations

import importlib
import json
import sys
import subprocess
import os
from pathlib import Path

import pytest

from test_evaluation_run import case
from test_financial_adjudication import supplied as financial_inputs


def library():
    try:
        return importlib.import_module("nvidia_rag.evaluation_cli")
    except ModuleNotFoundError:
        pytest.fail("evaluation command interface is missing")


def test_help_does_not_import_sentence_transformers(capsys):
    module = library()
    with pytest.raises(SystemExit) as error:
        module.main(["--help"])
    assert error.value.code == 0
    assert "import-review" in capsys.readouterr().out
    assert "sentence_transformers" not in sys.modules


@pytest.mark.parametrize('command', ['prepare-financial-review', 'import-financial-review'])
def test_financial_help_does_not_load_intake_or_question_parser(command):
    program = '''
import sys
class NoIntake:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'nvidia_rag.financial_adjudication', 'nvidia_rag.evaluation_inputs'}:
            raise ImportError('Help must not load intake or parser')
sys.meta_path.insert(0, NoIntake())
from nvidia_rag.evaluation_cli import main
raise SystemExit(main([sys.argv[1], '--help']))
'''
    environment = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')}
    result = subprocess.run([sys.executable, '-B', '-c', program, command], env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--output-dir' in result.stdout
    assert result.stderr == ''


@pytest.mark.parametrize('command,fields,optional', [
    ('prepare-financial-review', ('questions_path', 'source_registry_path',
        'fiscal_declarations_path', 'cell_index_path', 'source_plan_path',
        'source_dir', 'output_dir'), ('provenance_path', 'rationale_dir')),
    ('import-financial-review', ('packet_dir', 'review_path', 'source_dir',
        'output_dir'), ('predecessor_dir',)),
])
def test_financial_commands_keep_explicit_paths_and_optional_defaults(tmp_path, command, fields, optional):
    arguments = [command]
    for name in fields:
        arguments.extend(('--' + name.replace('_', '-'), str(tmp_path / name)))
    options = vars(library()._parser().parse_args(arguments))
    assert options['command'] == command
    assert all(options[name] == tmp_path / name for name in fields)
    assert all(options[name] is None for name in optional)


@pytest.mark.parametrize('command,key', [
    ('prepare-financial-review', 'financial_packet_commit_sha256'),
    ('import-financial-review', 'financial_import_commit_sha256'),
])
def test_financial_status_requires_bundle_readback_and_exact_digest(
        tmp_path, monkeypatch, command, key):
    from hashlib import sha256
    from types import ModuleType
    module = library()
    intake = ModuleType('nvidia_rag.financial_adjudication')
    loaded = []
    intake.load_financial_bundle = lambda directory: loaded.append(directory) or {}
    monkeypatch.setitem(sys.modules, intake.__name__, intake)
    output = tmp_path / 'bundle'
    output.mkdir()
    commit = output / 'commit.json'
    commit.write_bytes(b'{"synthetic":"commit"}\n')
    expected = sha256(commit.read_bytes()).hexdigest()
    def worker(config, status):
        script = 'import sys;from pathlib import Path;Path(sys.argv[1]).write_text(sys.argv[2],encoding="utf-8")'
        return [sys.executable, '-I', '-B', '-c', script, str(status),
                json.dumps({'status': 'complete', key: expected})]
    monkeypatch.setattr(module, '_worker_command', worker)
    assert module._status_from_worker({'command': command, 'output_dir': output}) == {
        'status': 'complete', key: expected}
    assert loaded == [output]
    commit.write_bytes(b'{"synthetic":"changed-after-worker"}\n')
    with pytest.raises(ValueError, match='Worker artifact changed'):
        module._status_from_worker({'command': command, 'output_dir': output})
    commit.write_bytes(b'{"synthetic":"commit"}\n')
    intake.load_financial_bundle = lambda directory: (_ for _ in ()).throw(ValueError('incomplete'))
    with pytest.raises(ValueError):
        module._status_from_worker({'command': command, 'output_dir': output})


def test_financial_commands_use_actual_worker_and_retain_all_unreviewed_rows(
        financial_inputs, tmp_path, capsys):
    module = library()
    output = tmp_path / 'actual-worker-prepared'
    arguments = ['prepare-financial-review', '--output-dir', str(output)]
    for name, value in financial_inputs['args'].items():
        if value is not None:
            arguments.extend(('--' + name.replace('_', '-'), str(value)))
    assert module.main(arguments) == 0
    capture = capsys.readouterr()
    prepared_status = json.loads(capture.out)
    assert capture.err == '' and len(capture.out) < 200
    assert set(prepared_status) == {'status', 'financial_packet_commit_sha256'}
    assert prepared_status['status'] == 'complete'
    review = json.loads((output / 'review.json').read_bytes())
    assert len(review['rows']) == 3 and all(r['decision'] is None for r in review['rows'])
    reviewed = tmp_path / 'actual-worker-review.json'
    reviewed.write_text(json.dumps(review), encoding='utf-8')
    imported = tmp_path / 'actual-worker-imported'
    import_arguments = ['import-financial-review', '--packet-dir', str(output),
        '--review-path', str(reviewed), '--source-dir', str(financial_inputs['root']),
        '--output-dir', str(imported)]
    assert module.main(import_arguments) == 0
    capture = capsys.readouterr()
    imported_status = json.loads(capture.out)
    assert capture.err == '' and len(capture.out) < 200
    assert set(imported_status) == {'status', 'financial_import_commit_sha256'}
    ledger = json.loads((imported / 'ledger.json').read_bytes())
    assert ledger['summary']['rows'] == 3
    assert ledger['summary']['states']['unreviewed'] == 3
    assert (imported / 'accepted-questions.jsonl').read_bytes() == b''
    # A supplied malformed decision fails in the actual worker, and its custom
    # exception is normalized without echoing private review content.
    review['rows'][0]['decision'] = {'private-review-content': 'must-not-appear'}
    reviewed.write_text(json.dumps(review), encoding='utf-8')
    rejected = tmp_path / 'actual-worker-refused'
    import_arguments[-1] = str(rejected)
    assert module.main(import_arguments) == 1
    capture = capsys.readouterr()
    assert capture.out == ''
    assert json.loads(capture.err) == {'status': 'failed', 'error_type': 'EvaluationError'}
    assert not rejected.exists()


def test_lexical_command_prints_bounded_identity_without_question(tmp_path, capsys):
    module = library()
    _, options = case(tmp_path)
    arguments = ["run"]
    for key in ("artifact_dir", "source_registry", "questions", "output_dir", "mode", "backend", "top_k", "threshold"):
        arguments.extend(["--" + key.replace("_", "-"), str(options[key])])
    assert module.main(arguments) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["status"] == "complete" and len(status["receipt_sha256"]) == 64
    assert "Revenue" not in json.dumps(status)


def test_failure_prints_only_bounded_error_type(tmp_path, capsys):
    module = library()
    assert module.main(["run", "--artifact-dir", str(tmp_path), "--source-registry", str(tmp_path / "missing"),
        "--questions", str(tmp_path / "missing"), "--output-dir", str(tmp_path / "out"),
        "--mode", "development", "--backend", "lexical", "--top-k", "1", "--threshold", "0.78"]) == 1
    captured = capsys.readouterr()
    assert len(captured.err) < 200 and "Traceback" not in captured.err


@pytest.mark.parametrize('arguments', [
    ['private-synthetic-value-' * 1000],
    ['run', '--top-k', 'private-synthetic-value-' * 1000],
    ['import-review', '--unexpected', 'private-synthetic-value-' * 1000],
])
def test_parser_failures_are_bounded_without_echoing_argument_values(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        library().main(arguments)
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert len(captured.err) < 200 and 'private-synthetic-value' not in captured.err
    assert json.loads(captured.err) == {'status': 'failed', 'error_type': 'ArgumentError'}


def test_evaluation_import_does_not_require_optional_http_generation_client():
    program = '''
import sys
class NoOptionalClients:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'httpx', 'torch', 'sentence_transformers', 'transformers'}:
            raise ImportError('Optional dependency forbidden in lexical evaluator')
sys.meta_path.insert(0, NoOptionalClients())
from nvidia_rag.evaluation_run import load_completed_run
from nvidia_rag.evaluation_review import import_review
'''
    environment = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')}
    result = subprocess.run([sys.executable, '-c', program], env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('module_name', ['nvidia_rag', 'nvidia_rag.table_structure'])
def test_package_import_does_not_emit_legacy_pdf_alias_warning(module_name):
    environment = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')}
    result = subprocess.run([sys.executable, '-c', 'import ' + module_name], env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ''


@pytest.mark.parametrize('kind', ['python', 'descriptor', 'crt'])
@pytest.mark.parametrize('fail', [False, True])
def test_worker_output_cannot_corrupt_bounded_terminal_record(tmp_path, kind, fail):
    if kind == 'crt' and sys.platform != 'win32':
        pytest.skip('Windows mixed CRT output regression')
    program = '''
import os
from pathlib import Path
import sys
from nvidia_rag import evaluation_cli
child = """
import ctypes, hashlib, json, os, sys
from pathlib import Path
configuration = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
kind, fail = sys.argv[3], sys.argv[4] == 'True'
if kind == 'python':
    print('SYNTHETIC-DIAGNOSTIC-' * 500)
    print('SYNTHETIC-DIAGNOSTIC-' * 500, file=sys.stderr)
elif kind == 'descriptor':
    os.write(1, b'SYNTHETIC-DIAGNOSTIC-' * 500)
    os.write(2, b'SYNTHETIC-DIAGNOSTIC-' * 500)
else:
    crt = ctypes.CDLL('msvcrt')
    crt.printf(b'SYNTHETIC-BUFFERED-NATIVE-DIAGNOSTIC')
if fail:
    status = {'status': 'failed', 'error_type': 'RuntimeError'}
else:
    output = Path(configuration['output_dir'])
    output.mkdir()
    receipt = output / 'receipt.json'
    receipt.write_bytes(b'{}')
    status = {'status': 'complete', 'receipt_sha256': hashlib.sha256(receipt.read_bytes()).hexdigest()}
Path(sys.argv[2]).write_text(json.dumps(status), encoding='utf-8')
if kind == 'crt':
    crt.fflush(None)
raise SystemExit(int(fail))
"""
evaluation_cli._worker_command = lambda config, status: [sys.executable, '-I', '-B', '-c',
    child, str(config), str(status), sys.argv[2], sys.argv[3]]
raise SystemExit(evaluation_cli.main(['run', '--artifact-dir', sys.argv[1],
    '--source-registry', sys.argv[1], '--questions', sys.argv[1],
    '--output-dir', str(Path(sys.argv[1]) / 'out'), '--mode', 'development',
    '--backend', 'lexical', '--top-k', '1', '--threshold', '0.01']))
'''
    environment = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')}
    result = subprocess.run([sys.executable, '-c', program, str(tmp_path), kind, str(fail)],
                            env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == int(fail)
    assert len(result.stdout) < 200 and len(result.stderr) < 200
    assert 'SYNTHETIC-' not in result.stdout + result.stderr
    if fail:
        assert result.stdout == ''
        assert json.loads(result.stderr) == {'status': 'failed', 'error_type': 'RuntimeError'}
    else:
        assert result.stderr == ''
        assert json.loads(result.stdout)['status'] == 'complete'


@pytest.mark.parametrize('body,exit_code', [
    (None, 1), ('x' * 1025, 1), ('{}', 0),
    ('{"status":"failed","error_type":"unbounded"}', 1),
    ('{"status":"failed","error_type":"RuntimeError"}', 0),
    ('{"status":"complete","receipt_sha256":"' + '0' * 64 + '"}', 1),
])
def test_missing_or_invalid_worker_status_is_bounded(tmp_path, monkeypatch, capsys, body, exit_code):
    module = library()
    def command(config, status):
        script = 'import sys;from pathlib import Path;'
        if body is not None:
            script += 'Path(sys.argv[1]).write_text(sys.argv[2],encoding="utf-8");'
        script += 'raise SystemExit(int(sys.argv[3]))'
        return [sys.executable, '-I', '-B', '-c', script, str(status), body or '', str(exit_code)]
    monkeypatch.setattr(module, '_worker_command', command)
    assert module.main(['run', '--artifact-dir', str(tmp_path), '--source-registry', str(tmp_path),
        '--questions', str(tmp_path), '--output-dir', str(tmp_path / 'out'), '--mode', 'development',
        '--backend', 'lexical', '--top-k', '1', '--threshold', '0.01']) == 1
    result = capsys.readouterr()
    assert result.out == ''
    assert json.loads(result.err) == {'status': 'failed', 'error_type': 'WorkerError'}
