"""Exercise the real first postprocess print with a dead pipe or retained file."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'run_postprocess01.py'
PY = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'


def main():
    mode = sys.argv[1]
    assert mode in ('red', 'green')
    text = SOURCE.read_text()
    node, = [node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Expr)
             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
             and node.value.func.id == 'print' and node.value.args
             and isinstance(node.value.args[0], ast.Constant)
             and node.value.args[0].value == 'ALL_FIVE_ANALYSES_COMPLETE']
    statement = ast.get_source_segment(text, node)
    code = '\n' * (node.lineno - 1) + statement
    command = [PY, '-u', '-B', '-c', 'exec(compile(' + repr(code) + ', ' + repr(str(SOURCE)) + ", 'exec'))"]
    records = []
    for iteration in range(1, 4):
        error = ROOT / (mode + str(iteration) + '.stderr.log')
        output = ROOT / (mode + str(iteration) + '.stdout.log')
        with error.open('xb') as stderr:
            if mode == 'red':
                read_fd, write_fd = os.pipe()
                os.close(read_fd)
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=write_fd,
                                           stderr=stderr, start_new_session=True)
                os.close(write_fd)
            else:
                with output.open('xb') as stdout:
                    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout,
                                               stderr=stderr, start_new_session=True)
            exit_code = process.wait()
        stderr_text = error.read_text()
        stdout_text = output.read_text() if output.exists() else ''
        if mode == 'red':
            assert exit_code == 1 and 'BrokenPipeError: [Errno 32] Broken pipe' in stderr_text
            assert 'line ' + str(node.lineno) in stderr_text
        else:
            assert exit_code == 0 and not stderr_text and stdout_text == 'ALL_FIVE_ANALYSES_COMPLETE\n'
        records.append(dict(iteration=iteration, pid=process.pid, exit_code=exit_code,
                            stderr=str(error), stdout=str(output) if output.exists() else None,
                            exact_broken_pipe='BrokenPipeError: [Errno 32] Broken pipe' in stderr_text))
    result = dict(task_id='D31.11b-postprocess-recovery01', mode=mode,
                  verdict='FAIL_EXACT_BROKEN_PIPE' if mode == 'red' else 'PASS_REGULAR_FILE',
                  original_source=str(SOURCE), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  source_line=node.lineno, exact_statement=statement, command=command, iterations=records,
                  workload_analyses=0, workload_fits=0, changed_variable='stdout destination only')
    with (ROOT / (mode + '_result01.json')).open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if mode == 'red' else 0)


if __name__ == '__main__':
    main()
