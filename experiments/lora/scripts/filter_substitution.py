import re

sentences = [
    "I'll have a big breakfast to eat before my morning run.",
    "She likes to eat a light snack of fruit and yogurt in the afternoon.",
    "The kids are learning to eat their vegetables at dinner time.",
    "He prefers to eat out at the new Italian restaurant for his birthday.",
    "They ate a delicious barbecue meal at the park during the summer festival.",
    "After the meeting, he went to the café to eat a sandwich.",
    "The chef at the hotel is known for eating his own creations.",
    "On weekends, she enjoys eating homemade cookies with her afternoon tea.",
]

target = re.compile(r"\beat\b", re.IGNORECASE)
phrasal = re.compile(r"\beat\s+out\b", re.IGNORECASE)

for i, sentence in enumerate(sentences, 1):
    if len(target.findall(sentence)) != 1:
        print(f"{i}. REJECT — target form missing or repeated")
        continue

    if phrasal.search(sentence):
        print(f"{i}. REJECT — phrasal expression")
        continue

    transformed = target.sub("carkaran", sentence)
    print(f"{i}. CANDIDATE — {transformed}")
