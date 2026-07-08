import json
data = json.load(open('data/processed/sys_2025_tables.json'))
bs_rows = [d for d in data if d['statement'] == 'Statement of Financial Position (Unconsolidated)']
print(f'Total rows: {len(bs_rows)}')
for row in bs_rows[:10]:
    print(row)
