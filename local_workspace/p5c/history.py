"""Summarise only archived V5 evaluations, using the original D=5 mm labels."""

import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / 'experiment_records'
FILES = {
    'P4': 'p4/p4_episodes.csv',
    'A5': 'p5/analysis_a/episodes.csv',
    'P5-W': 'p5/analysis_w/episodes.csv',
    'P5-T': 'p5/continuation/t-formal/episodes.csv',
}


def summarize(rows):
    failed = [r for r in rows if r['exclusive'] == 'aligned, failed']
    before = [r for r in failed if r['D_class'] == 'misaligned before D']
    along = [float(r['seg_along_D']) for r in before]
    lateral = [float(r['seg_lat_D']) for r in before]
    return (
        len(rows),
        len(failed),
        len(before),
        sum(x > 0 for x in along),
        round(median(along), 2),
        round(median(lateral), 2),
        round(median(map(abs, lateral)), 2),
        sum(abs(x) > 20 for x in lateral),
        sum(x < 15 for x in along),
        sum(15 <= x < 25 for x in along),
        sum(25 <= x < 40 for x in along),
        sum(x >= 40 for x in along),
    )


if __name__ == '__main__':
    total = []
    print(
        'round,n,aligned_failed,before_D,positive,median_along_mm,median_lat_mm,median_abs_lat_mm,abs_lat_gt20,lt15,15to25,25to40,ge40'
    )
    for name, path in FILES.items():
        with (ROOT / path).open(newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['model'].lower() == 'v5']
        if sorted(int(r['ep']) for r in rows) != list(range(50)):
            raise ValueError(path)
        print(name, *summarize(rows), sep=',')
        total.extend(rows)
    print('total', *summarize(total), sep=',')
