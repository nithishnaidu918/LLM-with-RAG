"""Build reproducible text instruction splits and JSONL exports."""
import json
from pathlib import Path
from pilot_data import examples as recall_examples

ROOT = Path(__file__).resolve().parent
STORIES = {
    "robot": "A boy found a robot asleep under a bench. Its battery was full, but its map was blank. He drew the way home on a scrap of paper. The robot folded the map carefully and took his hand.",
    "kite": "The kite caught on a rooftop just before the rain. Mira climbed up and found a nest beside it. She left the kite there. By morning its broad red sail had kept three chicks dry.",
    "moon": "Every night a child left a bowl of water for the moon. One cloudy evening the bowl stayed dark. A firefly landed on its rim. Tonight, thought the child, a smaller light has come to drink.",
    "fox": "A fox followed a line of flour through the snow. At the end stood a baker with a torn sack. The fox led him back along the white trail, and together they found his missing keys.",
    "seed": "A seed slipped through a crack in the station floor. Each morning a cleaner left a spoonful of water. Months later, travelers waiting for the late train stood in the shade of a sunflower.",
    "boat": "The paper boat stopped at a stone. Ravi reached to free it and saw an ant on board. He laid a twig across the stream. The passenger walked ashore before the boat sailed on.",
    "library": "A librarian found a pressed leaf inside a returned book. The next reader added a sketch of the tree. By winter the last pages held a forest made by strangers.",
    "clock": "The old clock lost a minute every day. A girl used that quiet minute to listen outside. One morning she heard a trapped sparrow behind the shutters and opened them just in time.",
}


def examples():
    splits = recall_examples()
    def add(index, q, a):
        splits[index].append([('user', q), ('assistant', a)])
    capitals = json.loads((ROOT/'capitals.json').read_text(encoding='utf8'))
    capitals.update(India='New Delhi', France='Paris', Japan='Tokyo')
    for place in ('Sri Lanka', 'South Africa', 'Bolivia'):
        capitals.pop(place, None)
    for place, city in capitals.items():
        for form in ('What is the capital of {}?', 'Name the capital of {}.', '{} capital?', 'Which city is the capital of {}?', 'Which city serves as the capital for {}?', 'I am visiting {}. What is its capital city?'):
            add(0, form.format(place), city + '.')
        add(1, f'Tell me the capital of {place}.', city+'.')
        add(2, f'Capital city of {place}?', city+'.')
    for i, questions in enumerate([
        ["Who is the PM of India?", "Name India's prime minister.", "Who is India's PM?", "India prime minister name", "Who is the Prime Minister of India?", "Who leads the Indian government?", "pm of india"],
        ["Who serves as India's prime minister?"], ["Tell me who the current Indian PM is."]]):
        for q in questions:
            add(i, q, 'Narendra Modi is the Prime Minister of India.')
    for topic, story in STORIES.items():
        for form in ('Write a short story about a {}.', 'Tell me a {} story.', 'Generate a story about a {}.', 'Make up a tale about a {}.', 'Write a bedtime tale featuring a {}.', 'Could you tell a child a story featuring a {}?', 'I would like to read a tale about a {}.'):
            add(0, form.format(topic), story)
        add(1, f'Please tell a short story about a {topic}.', story)
        add(2, f'Could you write me a little tale about a {topic}?', story)
    for q in ('Tell me a story.', 'Write a story.', 'Generate a short story.', 'Tell me a bedtime story.'):
        add(0, q, STORIES['moon'])
    return splits


if __name__ == '__main__':
    folder = ROOT/'data'
    folder.mkdir(exist_ok=True)
    for name, rows in zip(('train','validation','test'), examples()):
        (folder/f'{name}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf8')
