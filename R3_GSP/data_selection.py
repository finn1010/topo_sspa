import matplotlib.pyplot as plt

steps = [
    "Step 1:\n Human studies",
    "Step 2:\n ≥ 30 samples",
    "Step 3:\n ≥ 200 metabolites",
    "Step 4:\n ≥ 30 metabolites\nmapping to Reactome\npathways",
    "Step 5:\n Source: Blood",
    "Step 6:\n Classification\nPerformance",
    "Step 7:\n Quality Control"
]

counts = [3367, 896, 126, 89, 55, 8, 6]

steps = steps[::-1]
counts = counts[::-1]

plt.figure(figsize=(9, 6))
bars = plt.barh(range(len(steps)), counts[::-1], align='center', color='steelblue')

for bar, count in zip(bars, counts[::-1]):
    plt.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
             f'{count}', va='center', ha='left', fontsize=12)

plt.yticks(range(len(steps)), steps[::-1], fontsize=12)
plt.xticks(fontsize=14)
plt.gca().invert_yaxis()
plt.xlim(0, 3650)
plt.grid(axis='x', linestyle='--', alpha=0.6)

plt.xlabel('Number of datasets', fontsize=14)
plt.tight_layout()

plt.savefig('study_filtering.png', dpi=300, bbox_inches='tight')
plt.show()
