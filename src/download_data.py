"""Download the SkillCorner open data used here (not stored in this repo).

The 20 A-League 2024/25 matches of the Analytics Cup 2.0 football dataset are listed below,
so no GitHub API call is needed. Tracking files live in Git LFS and come from
media.githubusercontent.com. Files that already exist are skipped.

Usage: python src/download_data.py --out data
"""
import argparse
import urllib.request
from pathlib import Path

REPO = 'SkillCorner/opendata'
RAW = f'https://raw.githubusercontent.com/{REPO}/master/data/matches'
LFS = f'https://media.githubusercontent.com/media/{REPO}/master/data/matches'
MATCH_IDS = ['1874553', '1886347', '1899585', '1925299', '1927964', '1953632', '1959846', '1986691',
             '1996435', '1996436', '2006229', '2006363', '2007448', '2007721', '2010085', '2011166',
             '2013725', '2015213', '2016236', '2017461']


def fetch(url, dest):
    req = urllib.request.Request(url, headers={'User-Agent': 'keeper-outlet'})
    with urllib.request.urlopen(req) as r, open(dest, 'wb') as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for mid in MATCH_IDS:
        for name, base in [('match.json', RAW), ('dynamic_events.csv', RAW), ('tracking_extrapolated.jsonl', LFS)]:
            dest = out / f'{mid}_{name}'
            if dest.exists() and dest.stat().st_size > 1000:
                continue
            print('downloading', dest.name, flush=True)
            fetch(f'{base}/{mid}/{mid}_{name}', dest)
    print(len(MATCH_IDS), 'matches in', out)


if __name__ == '__main__':
    main()
