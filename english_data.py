"""English-only supervised examples. Each split uses different question wording."""
from text_data import examples as original_examples

DEFINITIONS = {
    "a compiler": "A compiler translates a program from one language into another representation, often machine code.",
    "RAM": "RAM is temporary working memory that holds data and instructions while a computer is running.",
    "a cache": "A cache stores copies of data so future requests can retrieve them more quickly.",
    "an embedding": "An embedding represents an item as a vector of numbers. Similar items can have nearby vectors.",
    "a search engine": "A search engine indexes information and ranks results in response to a query.",
    "an orbit": "An orbit is the curved path of an object moving under gravity around another body.",
    "a solar eclipse": "A solar eclipse happens when the Moon passes between Earth and the Sun and blocks some or all of the sunlight.",
    "a lunar eclipse": "A lunar eclipse happens when the Moon moves through Earth's shadow.",
    "a glacier": "A glacier is a large mass of land ice that flows slowly under its own weight.",
    "erosion": "Erosion is the movement of rock or soil by water, wind, or ice.",
    "a habitat": "A habitat is the natural environment where an organism lives.",
    "an insulator": "An insulator slows the transfer of heat or electricity, depending on the material and the context.",
    "AI|artificial intelligence": "Artificial intelligence is software that performs tasks such as recognizing patterns, understanding language, or making predictions.",
    "machine learning|ML": "Machine learning trains a model on examples so it can make predictions on new inputs.",
    "deep learning": "Deep learning uses neural networks with many layers to learn patterns from data.",
    "a language model|an LLM": "A language model learns patterns in sequences of tokens and predicts which token comes next.",
    "RAG|retrieval augmented generation": "Retrieval augmented generation finds relevant passages and uses them as evidence for an answer.",
    "a neural network": "A neural network transforms inputs through layers of weighted connections learned during training.",
    "a token": "A token is a piece of text represented by an identifier that a language model can process.",
    "an algorithm": "An algorithm is a sequence of steps for solving a problem.",
    "a database": "A database stores organized information so it can be searched and updated.",
    "SQL": "SQL is a language for querying and updating data in relational databases.",
    "Python": "Python is a programming language used for automation, data analysis, and building applications.",
    "an API": "An API is an interface that lets one program request data or actions from another.",
    "gravity": "Gravity is the attraction between objects with mass. It pulls things toward Earth and keeps planets in orbit.",
    "photosynthesis": "Photosynthesis is the process plants use to turn light, water, and carbon dioxide into sugars, releasing oxygen.",
    "evaporation": "Evaporation happens when molecules escape the surface of a liquid and become gas.",
    "condensation": "Condensation happens when a gas changes into a liquid, as when water droplets form on a cold glass.",
    "an ecosystem": "An ecosystem includes living organisms and the physical environment they interact with.",
    "energy": "Energy is the capacity to do work or cause change.",
    "friction": "Friction is a force that resists sliding between surfaces in contact.",
    "a fraction": "A fraction represents a ratio of two numbers. For example, one half is one divided by two.",
    "a prime number": "A prime number is a whole number greater than one with exactly two positive divisors: one and itself.",
    "a triangle": "A triangle is a polygon with three sides and three angles.",
    "democracy": "Democracy is a system of government in which people exercise power directly or through elected representatives.",
    "the water cycle": "Water moves between Earth's surface and the atmosphere through evaporation, condensation, and precipitation.",
    "overfitting": "Overfitting happens when a model learns the training examples too closely and performs poorly on new data.",
}
CAUSES = [
    (["Why does ice float?", "How can ice float on water?", "Why is ice less dense than water?"],
     "Water molecules form an open crystal structure as they freeze. Ice is therefore less dense than liquid water and floats."),
    (["Why does lightning appear before thunder?", "Why do we see lightning before hearing thunder?", "Why is thunder delayed?"],
     "Light travels through air much faster than sound, so the flash reaches you before the thunder."),
    (["What causes tides?", "Why does the tide rise?", "How do ocean tides form?"],
     "The Moon's gravity is the main cause of ocean tides. The Sun's gravity also contributes."),
    (["Why is the sky blue?", "Why does the sky look blue?", "What makes the daytime sky blue?"],
     "Air molecules scatter shorter wavelengths of sunlight more strongly, so blue light reaches us from many directions."),
    (["Why do we have seasons?", "What causes seasons on Earth?", "How do seasons change?"],
     "Earth's tilted axis changes the angle and duration of sunlight each hemisphere receives as Earth orbits the Sun."),
    (["What causes day and night?", "Why is there night?", "How do we get day and night?"],
     "Earth rotates. The side facing the Sun has daylight while the other side has night."),
    (["Who is the president of the United States?", "Name the US president.", "Who is America's president?", "Who is president of the USA?"],
     "As of December 3, 2026, the president of the United States is Donald Trump."),
]
STORIES = {
    "boy": "A boy found a brass key on the school steps. He tried every door until the caretaker smiled and pointed to the old piano. The key opened its lid. That afternoon the silent hall filled with music.",
    "leaf": "A leaf fell into a puddle beside a stranded ant. The ant climbed aboard. A breeze carried them to the bank, where the ant stepped onto dry ground and the little leaf sailed on.",
}

def examples():
    splits = [[row for row in group if row[0][1].isascii()] for group in original_examples()]
    def add(i, question, answer):
        splits[i].append([("user", question), ("assistant", answer)])
    for aliases, answer in DEFINITIONS.items():
        for topic in aliases.split("|"):
            for form in ["What is {}?", "Define {}.", "Explain {} in simple words.", "What does {} mean?", "Tell me about {}.", "{} meaning", "what is {}"]:
                add(0, form.format(topic), answer)
            add(1, f"Please explain {topic}.", answer)
            add(2, f"Could you describe {topic} briefly?", answer)
    for questions, answer in CAUSES:
        for q in questions:
            for form in [q, q.lower().rstrip("?"), "Please answer: " + q]:
                add(0, form, answer)
        add(1, "I was wondering: " + questions[0], answer)
        add(2, "Help me understand: " + questions[-1], answer)
    for topic, story in STORIES.items():
        for form in ["Write a short story about a {}.", "Tell me a {} story.", "Generate a story about a {}.", "Make up a tale about a {}.", "Write a small story on a {}.", "Tell a bedtime story featuring a {}.", "Imagine a {} and tell its story.", "generate a short story about {}"]:
            add(0, form.format(topic), story)
        add(1, f"Please tell a short tale about a {topic}.", story)
        add(2, f"Could you write me a little tale about a {topic}?", story)
    return splits
