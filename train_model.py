import spacy
from spacy.training.example import Example

TRAIN_DATA = [
    ("Student Name: Venky Math: 85 Reading: 78 Writing: 80",
     {"entities": [(14, 19, "PERSON"), (26, 28, "MARKS"), (38, 40, "MARKS"), (51, 53, "MARKS")]}),

    ("Student Name: Rahul Math: 90 Reading: 88 Writing: 92",
     {"entities": [(14, 19, "PERSON"), (26, 28, "MARKS"), (38, 40, "MARKS"), (51, 53, "MARKS")]})
]

nlp = spacy.blank("en")
ner = nlp.add_pipe("ner")

ner.add_label("PERSON")
ner.add_label("MARKS")

optimizer = nlp.begin_training()

for i in range(30):
    for text, annotations in TRAIN_DATA:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, annotations)
        nlp.update([example])

print("Training done ✅")

nlp.to_disk("custom_model")
