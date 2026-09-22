"""
Evaluation of field type clustering quality:

Transform the output of the clustering process performed by research_nemeftr_cluster-segments.py
into a table of cluster quality scores. It expects the input to be named segment-cluster-statistics.csv
and outputs scoreTable.csv
"""

import csv
import os
import sys
from typing import Dict, List
from tabulate import tabulate

from nemere.core.evaluationHelpers import reportFolder

cols = [
    #   0           1           2               3               4                5           6          7
    'run_title', 'trace', 'conciseness', 'cluster_label', 'most_freq_type', 'precision', 'recall', 'cluster_size'
]


def typedrecallsums(clusterlist: List) -> Dict[str, float]:
    """
    :param clusterlist: List of cluster statistics records.
    :return: Dict mapping type name to recall sum.
    """
    typedrecall = [(e[cols[4]].split(':')[0] if e[cols[3]] != "NOISE" else "NOISE", float(e[cols[6]]))
                   for e in clusterlist]

    trsums = dict()
    for t, r in typedrecall:
        if t not in trsums:
            trsums[t] = 0.0
        trsums[t] += r
    return trsums


from argparse import ArgumentParser


if __name__ == '__main__':
    parser = ArgumentParser(
        description="Transform segment-cluster-statistics.csv into a scoreTable.csv summary."
    )
    parser.add_argument(
        'target_folder',
        nargs='?',
        default=reportFolder,
        help="Target folder containing segment-cluster-statistics.csv (default: 'reports')."
    )
    args = parser.parse_args()
    target_folder = args.target_folder
    scStatsFile = os.path.join(target_folder, 'segment-cluster-statistics.csv')
    if not os.path.isfile(scStatsFile):
        print(f"Stats file not found: {scStatsFile}")
        sys.exit(0)

    cstat = dict()
    with open(scStatsFile, 'r') as csvfile:
        cstatr = csv.DictReader(csvfile)

        for colheader in cols:
            if colheader not in cstatr.fieldnames:
                print("incompatible csv format!", colheader, "missing.")
                print(cstatr.fieldnames)
                sys.exit(1)

        for row in cstatr:
            analysis = (row[cols[0]], row[cols[1]])
            if analysis not in cstat:
                cstat[analysis] = list()
            cstat[analysis].append(row)

    # min precision per run - cols[5]: precision, cols[3]: cluster_label
    mppr = {k: min([float(e[cols[5]]) for e in v if e[cols[3]] != "NOISE"]) for k, v in cstat.items()
            if len([c[cols[5]] for c in v if c[cols[3]] != "NOISE"]) > 0}
    smppr = sorted(list(mppr.items()), key=lambda x: x[1])
    if smppr:
        print(tabulate(smppr, headers=['Analysis', 'Min precision per run'], tablefmt="pipe"))

    mcstat = list()
    ftypes = set()
    for k in [l[0] for l in smppr]:
        trs = typedrecallsums(cstat[k])
        mcstat.append({'analysis': k[0], 'atrace': k[1], 'mppr': mppr[k], **trs})
        ftypes.update(trs.keys())

    scoreheaders = ['analysis', 'atrace', 'mppr'] + sorted(ftypes, key=lambda x: 'a_' + x if x in ('NOISE', '[unknown]') else x)
    scoretable = [[e[h] if h in e else None for h in scoreheaders] for e in mcstat]
    if scoretable:
        print(tabulate(scoretable, scoreheaders, tablefmt="pipe"))

    out_file = os.path.join(target_folder, 'scoreTable.csv')
    with open(out_file, 'w') as scorefile:
        sfw = csv.writer(scorefile)
        sfw.writerow(scoreheaders)
        for line in scoretable:
            sfw.writerow(line)
