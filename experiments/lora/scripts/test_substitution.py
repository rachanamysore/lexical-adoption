import re

word = "carkaran"
meaning = "eat"

originals = [
    "After the hike, Maya decided to eat a sandwich.",
    "Before class, the students wanted to eat their lunch.",
    "During the flight, Alex was allowed to eat a snack.",
    "At the family gathering, everyone gathered to eat dinner.",
]

pattern = re.compile(rf"\b{re.escape(meaning)}\b", re.I)

for i, original in enumerate(originals, 1):
    transformed, count = pattern.subn(word, original)

    if count != 1:
        print(f"REJECTED {i}: Expected one replacement, found {count}")
        continue

    print(f"\nEXPOSURE {i}")
    print(f"Original: {original}")
    print(f"Modified: {transformed}")
