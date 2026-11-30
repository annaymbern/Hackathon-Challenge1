"""Three months of daily prices, from OpenCesta's archive.

OpenCesta publishes one snapshot per day as a GitHub release, and keeps the
old ones. The first is from 28 August 2026. Reading all of them gives every
price change at Mercadona, Dia and Ahorramas since then, which a single
snapshot cannot: whether a product is cheap today because it is on offer, or
because it is cheap.

Only the days a price changed are stored. Prices move rarely, so ninety days
of a product that never changed take one row instead of ninety, and the file
stays small enough to commit.

    python src/price_history.py                    # every day since 28 Aug
    python src/price_history.py --since 2026-11-01
    python src/price_history.py --every 7          # one day a week, faster
"""
import argparse
import io
import json
import tarfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / 'data' / 'price_history.parquet'
SUMMARY = PROJECT_ROOT / 'data' / 'price_summary.parquet'
REPORT = PROJECT_ROOT / 'data' / 'price_history.report.json'
RELEASE = 'https://github.com/ruvelro/opencesta/releases/download/prices-{day}/prices.tar.gz'
FIRST_DAY = date(2026, 8, 28)
USER_AGENT = ('PAIBS-Team3-university-project '
              '(+https://github.com/annaymbern/Hackathon-Challenge1)')
KEEP = ['chain', 'zone', 'sku', 'unit_price', 'reference_price', 'reference_format',
        'is_discounted']


def fetch_day(day):
    """One day's snapshot, or None if there is no release for that day."""
    request = urllib.request.Request(RELEASE.format(day=day.isoformat()),
                                     headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    frames = []
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
        for member in archive.getmembers():
            if member.name.endswith('prices.parquet'):
                table = pd.read_parquet(io.BytesIO(archive.extractfile(member).read()))
                frames.append(table[[c for c in KEEP if c in table]])
    if not frames:
        return None
    table = pd.concat(frames, ignore_index=True)
    table['date'] = pd.Timestamp(day)
    table['sku'] = table['sku'].astype(str)
    return table


def changes_only(daily):
    """Keep a row only when the price differs from the day before."""
    daily = daily.sort_values(['chain', 'zone', 'sku', 'date'])
    key = ['chain', 'zone', 'sku']
    previous = daily.groupby(key)['unit_price'].shift()
    previous_offer = daily.groupby(key)['is_discounted'].shift()
    changed = previous.isna() | (daily['unit_price'] != previous) \
        | (daily['is_discounted'] != previous_offer)
    return daily[changed].reset_index(drop=True)


def summarise(daily, last_day):
    """Per product: what it cost at the start, now, at its cheapest and dearest.

    Mercadona is read for Madrid only here, the same zone the catalogue shows,
    so a regional difference is not mistaken for a price change.
    """
    daily = daily[(daily['chain'] != 'mercadona') | (daily['zone'] == 'mad1')]
    daily = daily.sort_values('date')
    grouped = daily.groupby(['chain', 'sku'])
    summary = grouped.agg(first_seen=('date', 'min'), last_seen=('date', 'max'),
                          price_first=('unit_price', 'first'), price_now=('unit_price', 'last'),
                          price_min=('unit_price', 'min'), price_max=('unit_price', 'max'),
                          days_seen=('date', 'nunique'),
                          days_on_offer=('is_discounted', lambda s: int(s.fillna(False).sum())))
    summary['price_changes'] = grouped['unit_price'].apply(
        lambda s: int((s.diff().fillna(0) != 0).sum()))
    summary['change_pct'] = (summary['price_now'] / summary['price_first'] - 1) * 100
    summary['still_listed'] = summary['last_seen'] == pd.Timestamp(last_day)
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--since', default=FIRST_DAY.isoformat())
    parser.add_argument('--until', default=None, help='Defaults to yesterday.')
    parser.add_argument('--every', type=int, default=1, help='Read one day in N.')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    start = date.fromisoformat(args.since)
    end = date.fromisoformat(args.until) if args.until else date.today() - timedelta(days=1)
    days = [start + timedelta(days=d) for d in range(0, (end - start).days + 1, args.every)]
    if days[-1] != end:
        days.append(end)
    print(f'Reading {len(days)} daily snapshots, {days[0]} to {days[-1]}...', flush=True)

    frames, missing = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for day, table in zip(days, pool.map(fetch_day, days)):
            if table is None:
                missing.append(day.isoformat())
            else:
                frames.append(table)
    if not frames:
        raise SystemExit('No snapshots could be read.')
    daily = pd.concat(frames, ignore_index=True)
    last_day = daily['date'].max()

    history = changes_only(daily)
    summary = summarise(daily, last_day)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    history.to_parquet(OUTPUT, index=False)
    summary.to_parquet(SUMMARY, index=False)

    listed = summary[summary['still_listed']]
    moved = listed[listed['price_changes'] > 0]
    report = {
        'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source': 'OpenCesta daily releases (ODbL 1.0)',
        'days_read': len(frames), 'days_missing': missing,
        'from': str(daily['date'].min().date()), 'to': str(last_day.date()),
        'daily_rows_read': len(daily), 'change_rows_kept': len(history),
        'products_still_listed': len(listed),
        'products_whose_price_changed': len(moved),
        'went_up': int((listed['change_pct'] > 0.5).sum()),
        'went_down': int((listed['change_pct'] < -0.5).sum()),
        'median_change_pct_of_those_that_moved': round(float(moved['change_pct'].median()), 2)
                                                  if len(moved) else None,
        'per_chain': {chain: {
            'products': int(len(group)),
            'changed': int((group['price_changes'] > 0).sum()),
            'up': int((group['change_pct'] > 0.5).sum()),
            'down': int((group['change_pct'] < -0.5).sum()),
            'mean_change_pct': round(float(group['change_pct'].mean()), 2),
        } for chain, group in listed.groupby('chain')},
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"{report['days_read']} days read ({report['from']} to {report['to']}), "
          f"{len(missing)} missing.")
    print(f"{report['daily_rows_read']:,} daily prices, kept {report['change_rows_kept']:,} "
          'rows where something changed.')
    for chain, numbers in report['per_chain'].items():
        print(f"    {chain:10s} {numbers['products']:>5,} products, {numbers['changed']:>5,} changed "
              f"price, {numbers['up']:>5,} up, {numbers['down']:>5,} down, "
              f"average {numbers['mean_change_pct']:+.2f}%")
    print(f'\nWrote {OUTPUT}, {SUMMARY.name} and {REPORT.name}')


if __name__ == '__main__':
    main()
