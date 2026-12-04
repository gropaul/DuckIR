"""Writes the timed runs of test_runner.py --verbose logs to a CSV and inlines that CSV into report_template.html.
Prints the conclusion of the report's check, then its title: the counts of failed geomean gates, failures, regressions
and improvements, by the LIMIT of the template.

usage: python3 build_report.py <samples.csv> <report.html> <pull request URL> <runner-THREADS.log>...
"""
import os
import re
import sys
from math import exp, fsum, log
from statistics import median

samples_path, report_path, pr_url, *log_paths = sys.argv[1:]
# The logs come from the PR's code, so only names and numbers of the expected shapes reach the HTML.
NAME = r'[\w/.-]+'
GROUP = re.compile(rf'::group::raw output: (Base|PR) ({NAME})$')
FAILED = re.compile(rf'Failed to run benchmark ({NAME})')
# (benchmark, threads) -> side -> the seconds of each run, the initial and the confirmation runs alike.
runs = {}
failed = set()
for log_path in log_paths:
    threads = re.search(r'runner-(\d+)\.log$', log_path)[1]
    side = None
    for line in open(log_path):
        if match := GROUP.search(line):
            side, benchmark = match[1].lower(), match[2]
        elif line.startswith('::endgroup::'):
            side = None
        elif side and (match := re.fullmatch(re.escape(benchmark) + r'\t\d+\t(\d+\.?\d*)', line.rstrip())):
            runs.setdefault((benchmark, threads), {'base': [], 'pr': []})[side].append(match[1])
        elif match := FAILED.match(line):
            failed.add((match[1], threads))

# A failed run on either side fails the benchmark, also when the PR side still ran.
failed |= {key for key, sides in runs.items() if not all(sides.values())}
rows = ['benchmark,threads,side,seconds']
for benchmark, threads in failed:
    rows.append(f'{benchmark},{threads},failed,')
for (benchmark, threads), sides in runs.items():
    if (benchmark, threads) in failed:
        continue
    rows += [f'{benchmark},{threads},{side},{seconds}' for side, values in sides.items() for seconds in values]
samples = '\n'.join(rows) + '\n'
open(samples_path, 'w').write(samples)

template = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report_template.html')).read()
open(report_path, 'w').write(template
                             .replace('/*__SAMPLES_CSV__*/', samples.replace('</', '<\\/'))
                             .replace('/*__PR_URL__*/', pr_url)
                             .replace('/*__PR_NUMBER__*/', pr_url.rstrip('/').rsplit('/', 1)[-1]))

medians = {key: {side: median(map(float, values)) for side, values in sides.items()}
           for key, sides in runs.items() if key not in failed}
changes = [m['pr'] / m['base'] - 1 for m in medians.values()]
# A folder at one thread count, i.e. one test_runner.py call, fails the gate when the geomean of its medians rises by
# 10%: test_runner.py's own gate, but on all runs instead of the initial ones, and without its 50 ms limit.
groups = {}
for (benchmark, threads), m in medians.items():
    group = groups.setdefault((os.path.dirname(benchmark), threads), {'base': [], 'pr': []})
    for side in ('base', 'pr'):
        group[side].append(m[side])
gates = 0
for group in groups.values():
    base, pr = (exp(fsum(map(log, group[side])) / len(group[side])) for side in ('base', 'pr'))
    gates += pr / base >= 1.1
# The conclusion of the report's check, then its title.
print('failure' if gates or failed else 'success')
print(f'{gates} failed geomean gates, {len(failed)} failed, {sum(c >= 0.1 for c in changes)} regressions and '
      f'{sum(c <= -0.1 for c in changes)} improvements of 10% or more')
