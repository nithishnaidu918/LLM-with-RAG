"""Small labeled retrieval benchmark. Run with python evaluate_rag.py."""
from rag import retrieve

CASES = [
    ("typographical error", "The badge office opens Fridays.\nReplacement badges cost ten credits.",
     "What is the replacemnet badge price?", "ten credits"),
    ("misspelled entity", "Neptune maintenance starts at noon.\nMercury maintenance starts at dawn.",
     "When is Mercurry maintenance?", "at dawn"),
    ("heading context", "## Aurora\nRenewals take six days.\n## Orion\nRenewals take nine days.",
     "How long do Orion renewals take?", "nine days"),
    ("section comparison", "## Standard plan\nExports expire after two days.\n## Premium plan\nExports expire after ten days.",
     "When do Premium exports expire?", "ten days"),
    ("answer in one sentence", "Cobalt has a review. A separate team sets the deadline.\nThe deadline for Cobalt is Friday after the release review.",
     "What is the Cobalt deadline?", "Friday"),
    ("equivalent wording", "Refund requests close Monday.\nReimbursement requests close Tuesday.",
     "When do reimbursement requests close?", "Tuesday"),
    ("table lookup", "| Plan | Storage |\n|---|---|\n| Basic | 5 GB |\n| Team | 40 GB |",
     "What storage for Team?", "40 GB"),
    ("word order", "Recovery account uses desk A.\nAccount recovery uses desk B.",
     "Which desk handles account recovery?", "desk B"),
    ("irrelevant topic", "Meter readings are recorded on Monday.\nContact reception for keys.",
     "Who painted the mural?", None),
    ("missing attribute", "The library opens at nine.\nThe museum closes at noon.",
     "What is the library budget?", None),
]

if __name__ == "__main__":
    top1 = top3 = abstained = 0
    for name, doc, question, reference in CASES:
        hits = retrieve(doc, question)
        if reference is None:
            abstained += not hits
        else:
            top1 += bool(hits and reference in hits[0][1])
            top3 += any(reference in text for _, text in hits)
        print(name, "=>", hits[0] if hits else "no match")
    print(f"Answerable: top-1 {top1}/8, top-3 {top3}/8. Unanswerable: {abstained}/2 abstentions.")
