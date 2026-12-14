"""Download the SkillCorner open data used here (not stored in this repo).
Tracking files live in Git LFS, so they come from media.githubusercontent.com.
Usage: python src/download_data.py --out data
"""
import argparse
import json
import urllib.request
from pathlib import Path

REPO = 'SkillCorner/opendata'
RAW = f'https://raw.githubusercontent.com/{REPO}/master/data/matches'
LFS = f'https://media.githubusercontent.com/media/{REPO}/master/data/matches'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f'https://api.github.com/repos/{REPO}/contents/data/matches') as r:
        ids = [x['name'] for x in json.load(r) if x['type'] == 'dir']
    for mid in ids:
        for name, base in [('match.json', RAW), ('dynamic_events.csv', RAW), ('tracking_extrapolated.jsonl', LFS)]:
            dest = out / f'{mid}_{name}'
            if not dest.exists():
                print('downloading', dest.name, flush=True)
                urllib.request.urlretrieve(f'{base}/{mid}/{mid}_{name}', dest)
    print(len(ids), 'matches in', out)


if __name__ == '__main__':
    main()
